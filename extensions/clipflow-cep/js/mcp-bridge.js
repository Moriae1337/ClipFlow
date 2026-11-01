/* Local MCP transport; only the existing plan importer is exposed. */
(function (global) {
  function start(options) {
    var load = typeof require === "function" ? require : global.cep_node.require;
    var fs = load("fs"), path = load("path"), http = load("http");
    var token = load("crypto").randomBytes(32).toString("hex");
    var discovery = options.discoveryPath || path.join(load("os").tmpdir(), "clipflow-ae-bridge.json");
    var requests = Object.create(null), active = false, count = 0;
    var server = http.createServer(function (request, response) {
      function reply(code, value) {
        response.writeHead(code, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        response.end(JSON.stringify(value));
      }
      if (request.headers.origin || request.headers.authorization !== "Bearer " + token) {
        reply(403, { error: "Unauthorized local bridge request" }); return;
      }
      if (request.method !== "POST" || request.url !== "/imports") {
        reply(404, { error: "Unknown bridge operation" }); return;
      }
      var body = "", oversized = false;
      request.setEncoding("utf8");
      request.on("data", function (chunk) {
        if (oversized) { return; }
        body += chunk;
        if (body.length > 16384) { oversized = true; reply(413, { error: "Request too large" }); }
      });
      request.on("end", function () {
        if (oversized) { return; }
        var input;
        try {
          input = JSON.parse(body);
          if (!input || typeof input.request_id !== "string" || !/^[a-zA-Z0-9_-]{1,128}$/.test(input.request_id) ||
              typeof input.plan_path !== "string" || !path.isAbsolute(input.plan_path) || !/\.json$/i.test(input.plan_path)) {
            throw new Error("Expected an import ID and an absolute JSON plan path");
          }
          var previous = requests[input.request_id];
          if (previous) {
            if (previous.path !== input.plan_path) { reply(409, { error: "Import ID belongs to a different plan" }); return; }
            reply(200, previous.result); return;
          }
          if (active || options.isBusy()) { reply(409, { error: "After Effects panel is busy; retry later" }); return; }
          // Keep receipts for this panel session; never evict a key and accidentally re-import it.
          if (count >= 1000) { reply(409, { error: "Import receipt limit reached; reopen the panel for new imports" }); return; }
          if (!fs.statSync(input.plan_path).isFile()) { throw new Error("Edit plan is not a file"); }
        } catch (error) { reply(400, { error: String(error.message || error) }); return; }
        var entry = { path: input.plan_path, result: { request_id: input.request_id, state: "pending" } };
        requests[input.request_id] = entry;
        count += 1;
        active = true;
        reply(202, entry.result);
        function done(result) {
          if (entry.result.state !== "pending") { return; }
          active = false;
          entry.result = { request_id: input.request_id, state: result && result.success === true ? "completed" : "failed" };
          if (entry.result.state === "completed") {
            entry.result.composition = result.composition;
            entry.result.message = result.message;
          } else { entry.result.error = result && result.error || "After Effects did not confirm the import"; }
        }
        try { options.importPlan(input.plan_path, done); }
        catch (error) { done({ success: false, error: String(error.message || error) }); }
      });
      request.on("error", function () {});
    });
    server.on("error", function (error) { if (options.onError) { options.onError(error); } });
    server.listen(0, "127.0.0.1", function () {
      var temporary = discovery + "." + token + ".tmp";
      try {
        fs.writeFileSync(temporary, JSON.stringify({ port: server.address().port, token: token }), { mode: 384 });
        fs.renameSync(temporary, discovery);
        if (options.onReady) { options.onReady(); }
      } catch (error) {
        server.close();
        if (options.onError) { options.onError(error); }
      }
    });
    function close() {
      server.close();
      try {
        if (JSON.parse(fs.readFileSync(discovery, "utf8")).token === token) { fs.unlinkSync(discovery); }
      } catch (ignored) {}
    }
    if (global.addEventListener) { global.addEventListener("unload", close); }
    return { close: close };
  }
  if (typeof module !== "undefined" && module.exports) { module.exports = { start: start }; }
  if (global) { global.ClipFlowMCPBridge = { start: start }; }
}(typeof window !== "undefined" ? window : {}));
