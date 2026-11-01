(function () {
  var $ = function (id) { return document.getElementById(id); };
  var running = false;
  var pollTimer = null;
  var workerLog = "";
  var panelLog = [];
  var generateButton = $("generate");
  var importButton = $("import-plan");

  function renderLog() {
    var text = panelLog.join("\n");
    if (workerLog) { text += (text ? "\n\n" : "") + workerLog; }
    $("log").textContent = text || "Ready.";
  }
  function log(message) {
    panelLog.unshift(message);
    if (panelLog.length > 30) { panelLog.pop(); }
    renderLog();
  }
  function setProgress(percent, message) {
    $("progress").value = percent;
    $("percentage").textContent = percent + "%";
    $("status").textContent = message;
  }
  function setRunning(value) {
    running = value;
    generateButton.disabled = value;
    importButton.disabled = value;
  }
  function hostCall(name, value, callback) {
    var argument = value === undefined ? "" : JSON.stringify(JSON.stringify(value));
    window.cep.evalScript("ClipFlowHost." + name + "(" + argument + ")", function (raw) {
      // CEP can return an empty string when a dialog is cancelled or when
      // ExtendScript has no value to return. Never JSON.parse an empty value.
      if (!raw || !String(raw).replace(/\s/g, "")) {
        callback({ success: true });
        return;
      }
      try { callback(JSON.parse(raw)); } catch (error) {
        callback({ success: false, error: "Invalid response from After Effects: " + raw });
      }
    });
  }
  try {
    window.ClipFlowMCPBridge.start({
      isBusy: function () { return running; },
      importPlan: function (path, done) {
        setRunning(true);
        setProgress(100, "Importing MCP edit into After Effects...");
        hostCall("importPlan", path, function (result) {
          setRunning(false);
          if (result.success !== true || !result.composition) {
            result = { success: false, error: result.error || "After Effects did not confirm a composition" };
          }
          setProgress(result.success ? 100 : 0, result.success ? "Complete" : "Import failed");
          log(result.message || result.error);
          done(result);
        });
      },
      onReady: function () { log("MCP import ready."); },
      onError: function (error) { log("MCP bridge unavailable: " + error.message); }
    });
  } catch (error) { log("MCP bridge unavailable: " + error.message); }
  function setOptions(select, items, placeholder, multiple) {
    select.innerHTML = "";
    if (!multiple) {
      var empty = document.createElement("option");
      empty.value = "";
      empty.textContent = placeholder;
      select.appendChild(empty);
    }
    (items || []).forEach(function (item) {
      var option = document.createElement("option");
      option.value = item.path;
      option.textContent = item.name;
      select.appendChild(option);
    });
  }
  function selectedValues(select) {
    var values = [];
    Array.prototype.forEach.call(select.options, function (option) {
      if (option.selected && option.value) { values.push(option.value); }
    });
    return values;
  }
  function addOptions(select, paths) {
    (paths || []).forEach(function (path) {
      var exists = Array.prototype.some.call(select.options, function (option) { return option.value === path; });
      if (!exists) {
        var option = document.createElement("option");
        option.value = path;
        option.textContent = path.split(/[\\/]/).pop();
        select.appendChild(option);
      }
      select.options[select.options.length - 1].selected = false;
      Array.prototype.forEach.call(select.options, function (option) {
        if (option.value === path) { option.selected = true; }
      });
    });
  }
  function choose(kind, target) {
    if (window.cep && window.cep.fs && window.cep.fs.showOpenDialogEx) {
      try {
        var isVideo = (kind === "video");
        var filters = isVideo
          ? ["mp4", "mov", "avi", "mkv", "m4v", "webm"]
          : ["mp3", "wav", "aac", "flac", "m4a"];
        var title = isVideo ? "Select Video Files" : "Select Music";
        var res = window.cep.fs.showOpenDialogEx(isVideo, false, title, "", filters);
        if (res && res.data && res.data.length) {
          var paths = (res.data instanceof Array) ? res.data : [res.data];
          if (isVideo) {
            addOptions(target, paths);
          } else {
            target.value = paths[0];
            addOptions(target, [paths[0]]);
            target.value = paths[0];
          }
          return;
        } else if (res && res.err === 0) {
          // User clicked Cancel in native dialog
          return;
        }
      } catch (cepFsError) {
        // Fall back to HTML input or hostCall if showOpenDialogEx throws
      }
    }

    var inputId = kind === "video" ? "video-file-input" : "audio-file-input";
    var fileInput = $(inputId);
    if (fileInput) {
      fileInput.value = "";
      fileInput.click();
      return;
    }

    hostCall(kind === "video" ? "chooseVideo" : "chooseAudio", undefined, function (result) {
      if (result.success && kind === "video" && result.paths) { addOptions(target, result.paths); }
      if (result.success && kind === "audio" && result.path) {
        target.value = result.path;
        addOptions(target, [result.path]);
        target.value = result.path;
      }
      if (!result.success && result.error) { log("Error: " + result.error); }
    });
  }
  function finishWithError(message) {
    window.clearTimeout(pollTimer);
    setRunning(false);
    setProgress(0, "Failed");
    log("Error: " + message);
  }
  function poll(job) {
    window.ClipFlowWorker.read(job, function (error, result) {
      if (!running) { return; }
      if (error) { finishWithError(error.message); return; }
      if (result.log) { workerLog = result.log; renderLog(); }
      if (result.error) { finishWithError(result.error); return; }
      if (result.progress) {
        setProgress(result.progress.percent || 0, result.progress.message || "Working...");
        if (result.progress.state === "error") { finishWithError(result.progress.message || "Generation failed."); return; }
        if (result.progress.state === "success") {
          setProgress(100, "Creating After Effects composition...");
          hostCall("importPlan", job.outputPath, function (importResult) {
            setRunning(false);
            if (!importResult.success) { finishWithError(importResult.error); return; }
            setProgress(100, "Complete");
            log(importResult.message || "Composition created.");
          });
          return;
        }
      }
      if (result.closed) {
        finishWithError("Worker exited before completing the edit (code " + result.exitCode + "). See the log.");
        return;
      }
      pollTimer = window.setTimeout(function () { poll(job); }, 1000);
    });
  }

  var projectVideos = $("project-videos");
  var projectAudio = $("project-audio");
  hostCall("listProjectMedia", undefined, function (result) {
    if (!result.success) { log("Error: " + result.error); return; }
    setOptions(projectVideos, result.videos, "Select project videos", true);
    setOptions(projectAudio, result.audios, "Select project music", false);
  });
  $("browse-video").addEventListener("click", function () { choose("video", projectVideos); });
  $("browse-audio").addEventListener("click", function () { choose("audio", projectAudio); });

  var videoFileInput = $("video-file-input");
  if (videoFileInput) {
    videoFileInput.addEventListener("change", function (e) {
      var files = e.target.files;
      var paths = [];
      for (var i = 0; i < files.length; i++) {
        if (files[i].path) { paths.push(files[i].path); }
      }
      if (paths.length) { addOptions(projectVideos, paths); }
    });
  }

  var audioFileInput = $("audio-file-input");
  if (audioFileInput) {
    audioFileInput.addEventListener("change", function (e) {
      var files = e.target.files;
      if (files.length && files[0].path) {
        var path = files[0].path;
        projectAudio.value = path;
        addOptions(projectAudio, [path]);
        projectAudio.value = path;
      }
    });
  }

  importButton.addEventListener("click", function () {
    if (running) { return; }
    setRunning(true);
    if (window.cep && window.cep.fs && window.cep.fs.showOpenDialogEx) {
      try {
        var res = window.cep.fs.showOpenDialogEx(false, false, "Select Edit Plan JSON", "", ["json"]);
        if (res && res.data && res.data.length) {
          var path = (res.data instanceof Array) ? res.data[0] : res.data;
          hostCall("importPlan", path, function (importResult) {
            setRunning(false);
            if (importResult.success) { log(importResult.message || "Composition created."); }
            else if (importResult.error) { log("Error: " + importResult.error); }
          });
          return;
        } else if (res && res.err === 0) {
          setRunning(false);
          return;
        }
      } catch (err) {}
    }
    hostCall("chooseAndImportPlan", undefined, function (result) {
      setRunning(false);
      if (result.success) { log(result.message || "Composition created."); }
      else if (result.error) { log("Error: " + result.error); }
    });
  });
  generateButton.addEventListener("click", function () {
    var videos = selectedValues(projectVideos);
    var audio = projectAudio.value;
    if (videos.length !== 1 || !audio) { log("Choose one source video and one music track first."); return; }
    var request = {
      videos: videos, audio: audio, duration: Number($("duration").value),
      theme: $("theme").value, apiKey: $("api-key").value,
      extensionPath: window.cep.getExtensionPath()
    };
    setRunning(true);
    setProgress(0, "Starting ClipFlow...");
    window.ClipFlowWorker.start(request, function (error, job) {
      if (error) { finishWithError(error.message); return; }
      log("Generation started.");
      poll(job);
    });
  });
}());
