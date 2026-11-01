/* Worker execution and file polling stay outside After Effects' scripting thread. */
(function (global) {
  function modules() {
    var load = typeof require === "function" ? require :
      (global.cep_node && global.cep_node.require);
    if (!load) { throw new Error("CEP Node.js is unavailable. Reopen the ClipFlow panel."); }
    return { fs: load("fs"), path: load("path"), url: load("url"),
      process: load("child_process"), env: load("process").env };
  }
  function tail(fs, file, callback) {
    fs.open(file, "r", function (error, fd) {
      if (error) { callback(error.code === "ENOENT" ? null : error, ""); return; }
      fs.fstat(fd, function (statError, stat) {
        if (statError) { fs.close(fd, function () {}); callback(statError, ""); return; }
        var length = Math.min(12000, stat.size);
        var load = typeof require === "function" ? require : global.cep_node.require;
        var buffer = load("buffer").Buffer.alloc(length);
        fs.read(fd, buffer, 0, length, stat.size - length, function (readError, bytes) {
          fs.close(fd, function () {});
          // Buffer conversion also handles a tail beginning inside a UTF-8 character.
          callback(readError, buffer.slice(0, bytes).toString("utf8"));
        });
      });
    });
  }
  global.ClipFlowWorker = {
    start: function (request, callback) {
      var node;
      try { node = modules(); } catch (error) { callback(error); return; }
      var root;
      try {
        root = /^file:/i.test(request.extensionPath) ?
          node.url.fileURLToPath(request.extensionPath) : request.extensionPath;
        if (!root || !node.path.isAbsolute(root)) {
          throw new Error("CEP did not provide an absolute extension installation path.");
        }
      } catch (error) { callback(error); return; }
      var worker = node.path.join(root, "worker", "ClipFlow.exe");
      var output = request.videos[0].replace(/\.[^.\\/]+$/, "") + ".clipflow-" + Date.now() + ".mp4";
      var plan = output.replace(/\.mp4$/, ".edit_plan.json");
      var progress = output.replace(/\.mp4$/, ".progress.json");
      var logPath = output + ".log";
      var args = ["generate"];
      if (request.videos.length !== 1) { callback(new Error("Choose one source video.")); return; }
      args.push("--video", request.videos[0]);
      args.push("--audio", request.audio, "--output", output, "--duration", String(request.duration || 20),
        "--theme", request.theme || "", "--max-model-dispatches", "16",
        "--catalog", node.path.join(node.path.dirname(output), ".clipflow-library", "catalog.sqlite3"));
      var env = Object.assign({}, node.env);
      if (request.apiKey) { env.OPENAI_API_KEY = request.apiKey; }
      node.fs.unlink(progress, function (unlinkError) {
        if (unlinkError && unlinkError.code !== "ENOENT") { callback(unlinkError); return; }
        node.fs.open(logPath, "w", function (openError, fd) {
          if (openError) { callback(openError); return; }
          var job = { outputPath: plan, progressPath: progress, logPath: logPath,
            closed: false, exitCode: null, error: null };
          try {
            var child = node.process.spawn(worker, args, {
              cwd: root, env: env, windowsHide: true, detached: true, stdio: ["ignore", fd, fd]
            });
            child.on("error", function (error) {
              job.error = error.message; job.closed = true;
              if (!child.pid) { callback(error); }
            });
            child.on("close", function (code) { job.exitCode = code; job.closed = true; });
            child.unref();
            job.process = child;
          } catch (error) { node.fs.close(fd, function () {}); callback(error); return; }
          node.fs.close(fd, function () {});
          if (child.pid) { callback(null, job); }
        });
      });
    },
    read: function (job, callback) {
      var node;
      try { node = modules(); } catch (error) { callback(error); return; }
      node.fs.readFile(job.progressPath, "utf8", function (error, text) {
        if (error && error.code !== "ENOENT") { callback(error); return; }
        var progress = null;
        if (!error) {
          try { progress = JSON.parse(text); } catch (ignored) { /* Tolerate an atomic replacement. */ }
        }
        tail(node.fs, job.logPath, function (logError, log) {
          callback(logError, { progress: progress, log: log, closed: job.closed,
            exitCode: job.exitCode, error: job.error });
        });
      });
    }
  };
}(window));
