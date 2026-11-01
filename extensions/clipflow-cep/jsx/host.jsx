/* Host-side bridge for the CEP panel. All functions return JSON strings. */
var ClipFlowHost = ClipFlowHost || {};

(function (host) {
    function response(value) { return JSON.stringify(value); }
    function success(data) { data = data || {}; data.success = true; return response(data); }
    function failure(error) { return response({ success: false, error: String(error) }); }
    function parse(value) { return value ? JSON.parse(value) : {}; }
    function mediaExtension(path) {
        return String(path).split('.').pop().toLowerCase();
    }
    function projectMedia() {
        var videos = [], audios = [];
        var videoTypes = { mp4: true, mov: true, avi: true, mkv: true, m4v: true, webm: true, mpg: true, mpeg: true };
        var audioTypes = { mp3: true, wav: true, aac: true, flac: true, m4a: true, ogg: true, aif: true, aiff: true };
        if (!app.project) { return { videos: videos, audios: audios }; }
        for (var index = 1; index <= app.project.numItems; index += 1) {
            var item = app.project.item(index);
            if (!(item instanceof FootageItem) || !item.file || !item.file.exists) { continue; }
            var path = item.file.fsName;
            var entry = { name: item.name, path: path };
            var extension = mediaExtension(path);
            if (videoTypes[extension]) { videos.push(entry); }
            if (audioTypes[extension]) { audios.push(entry); }
        }
        return { videos: videos, audios: audios };
    }
    function selectedFiles(value) {
        if (!value) { return []; }
        if (value instanceof Array) { return value; }
        return [value];
    }

    function readJson(file) {
        file.encoding = "UTF-8";
        if (!file.open("r")) { throw new Error("Could not open " + file.fsName); }
        var contents = file.read();
        file.close();
        return JSON.parse(contents);
    }
    function importOrFindFootage(file) {
        for (var index = 1; index <= app.project.numItems; index += 1) {
            var item = app.project.item(index);
            if (item instanceof FootageItem && item.file && item.file.fsName === file.fsName) { return item; }
        }
        return app.project.importFile(new ImportOptions(file));
    }
    function importPlanFile(planFile) {
        var plan = readJson(planFile);
        if (!plan.clips || !plan.clips.length) { throw new Error("The edit plan contains no video clips."); }
        if (!plan.music_path || plan.music_start === undefined || plan.music_end === undefined) {
            throw new Error("The edit plan is missing music timing.");
        }
        var firstVideo = new File(plan.clips[0].asset_path);
        var musicFile = new File(plan.music_path);
        if (!firstVideo.exists) { throw new Error("Source video not found: " + firstVideo.fsName); }
        if (!musicFile.exists) { throw new Error("Music file not found: " + musicFile.fsName); }

        if (!app.project) { app.newProject(); }
        app.beginUndoGroup("ClipFlow Import Plan");
        try {
            var footageByPath = {};
            var firstFootage = importOrFindFootage(firstVideo);
            footageByPath[firstVideo.fsName] = firstFootage;
            var duration = plan.music_end - plan.music_start;
            var composition = app.project.items.addComp(
                "ClipFlow - " + planFile.displayName.replace(/\.edit_plan\.json$/i, ""),
                firstFootage.width || 1920, firstFootage.height || 1080, firstFootage.pixelAspect || 1,
                duration, firstFootage.frameRate || 30
            );
            for (var i = 0; i < plan.clips.length; i += 1) {
                var clip = plan.clips[i];
                var videoFile = new File(clip.asset_path);
                if (!videoFile.exists) { throw new Error("Clip file not found: " + videoFile.fsName); }
                var footage = footageByPath[videoFile.fsName] || importOrFindFootage(videoFile);
                footageByPath[videoFile.fsName] = footage;
                var layer = composition.layers.add(footage);
                var start = clip.timeline_start - plan.music_start;
                layer.startTime = start - clip.source_start;
                layer.inPoint = start;
                layer.outPoint = clip.timeline_end - plan.music_start;
                layer.audioEnabled = false;
                layer.name = "SHOT " + (i + 1) + " | " + clip.source_start.toFixed(2) + "s-" + clip.source_end.toFixed(2) + "s";
            }
            var musicLayer = composition.layers.add(importOrFindFootage(musicFile));
            musicLayer.name = "MUSIC (planned section)";
            musicLayer.startTime = -plan.music_start;
            musicLayer.inPoint = 0;
            musicLayer.outPoint = duration;
            var dialogueOverlays = plan.dialogue_overlays || [];
            for (var dialogueIndex = 0; dialogueIndex < dialogueOverlays.length; dialogueIndex += 1) {
                var dialogue = dialogueOverlays[dialogueIndex];
                var voiceFile = new File(dialogue.asset_path);
                if (!voiceFile.exists) { throw new Error("Isolated voice stem not found: " + voiceFile.fsName); }
                var voiceLayer = composition.layers.add(importOrFindFootage(voiceFile));
                var voiceStart = dialogue.timeline_start - plan.music_start;
                var voiceDuration = dialogue.source_end - dialogue.source_start;
                voiceLayer.startTime = voiceStart - dialogue.source_start;
                voiceLayer.inPoint = voiceStart;
                voiceLayer.outPoint = Math.min(duration, voiceStart + voiceDuration);
                voiceLayer.name = "DIALOGUE " + (dialogueIndex + 1);
                if (voiceLayer.audio && voiceLayer.audio.audioLevels && dialogue.gain) {
                    var voiceDb = 20 * Math.log(dialogue.gain) / Math.LN10;
                    voiceLayer.audio.audioLevels.setValue([voiceDb, voiceDb]);
                }
            }
            composition.openInViewer();
            return composition.name;
        } finally {
            app.endUndoGroup();
        }
    }
    host.chooseVideo = function () {
        try {
            var filter = (File.fs === "Windows")
                ? "Video Files:*.mp4;*.mov;*.avi;*.mkv;*.m4v;*.webm,All Files:*.*"
                : function (f) { return (f instanceof Folder) || /\.(mp4|mov|avi|mkv|m4v|webm)$/i.test(f.name); };
            var files = selectedFiles(File.openDialog("Select video files", filter, true));
            var paths = [];
            for (var i = 0; i < files.length; i += 1) { paths.push(files[i].fsName); }
            return success(paths.length ? { paths: paths } : {});
        } catch (error) { return failure(error); }
    };
    host.chooseAudio = function () {
        try {
            var filter = (File.fs === "Windows")
                ? "Audio Files:*.mp3;*.wav;*.aac;*.flac;*.m4a,All Files:*.*"
                : function (f) { return (f instanceof Folder) || /\.(mp3|wav|aac|flac|m4a)$/i.test(f.name); };
            var file = File.openDialog("Select music", filter);
            return success(file ? { path: file.fsName } : {});
        } catch (error) { return failure(error); }
    };
    host.listProjectMedia = function () {
        try { return success(projectMedia()); }
        catch (error) { return failure(error); }
    };
    host.importPlan = function (rawPath) {
        try {
            var name = importPlanFile(new File(parse(rawPath)));
            return success({ composition: name, message: "Created '" + name + "'." });
        }
        catch (error) { return failure(error); }
    };
    host.chooseAndImportPlan = function () {
        try {
            var filter = (File.fs === "Windows")
                ? "Edit Plan JSON:*.json,All Files:*.*"
                : function (f) { return (f instanceof Folder) || /\.json$/i.test(f.name); };
            var plan = File.openDialog("Choose a ClipFlow .edit_plan.json file", filter);
            return plan ? success({ message: "Created '" + importPlanFile(plan) + "'." }) : success({});
        } catch (error) { return failure(error); }
    };
}(ClipFlowHost));
