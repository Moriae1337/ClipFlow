/* Minimal CEP bridge. Adobe injects __adobe_cep__ and window.cep into extension panels. */
(function (global) {
  global.cep = global.cep || {};
  global.cep.getExtensionPath = function () {
    if (!global.__adobe_cep__) {
      throw new Error("This panel must run inside After Effects.");
    }
    var path = global.__adobe_cep__.getSystemPath("extension");
    // Preserve URL escapes until Node converts the file URL to a native path.
    return /^file:/i.test(path) ? path : decodeURI(path);
  };
  if (!global.cep.evalScript) {
    global.cep.evalScript = function (script, callback) {
      if (!global.__adobe_cep__) {
        callback(JSON.stringify({ success: false, error: "This panel must run inside After Effects." }));
        return;
      }
      global.__adobe_cep__.evalScript(script, callback);
    };
  }
}(window));
