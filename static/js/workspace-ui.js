(function () {
    const VIDEO_EXTENSIONS = new Set([".mp4", ".mov", ".webm", ".mkv", ".avi"]);

    const state = {
        uploadedPath: "",
        outputPath: "",
        mediaType: "image",
        videoMeta: null,
        anonymizeAll: false,
        faces: [],
        selectedIds: new Set(),
        mode: "blur",
        pixelateStyle: "standard",
        maskStyle: "black_box",
        maskImagePath: "",
        activeScreen: "upload",
        isBusy: false,
        activeJobToken: 0,
        localPreviewUrl: "",
    };

    const elements = {
        splashScreen: document.getElementById("splashScreen"),
        uploadForm: document.getElementById("uploadForm"),
        imageFile: document.getElementById("imageFile"),
        selectedFile: document.getElementById("selectedFile"),
        uploadAnalyzeBtn: document.getElementById("uploadAnalyzeBtn"),
        quickAnonymizeBtn: document.getElementById("quickAnonymizeBtn"),
        processBtn: document.getElementById("processBtn"),
        modeSelect: document.getElementById("modeSelect"),
        pixelateStyle: document.getElementById("pixelateStyle"),
        maskStyle: document.getElementById("maskStyle"),
        maskImageFile: document.getElementById("maskImageFile"),
        maskImageStatus: document.getElementById("maskImageStatus"),
        pixelateOptions: document.getElementById("pixelateOptions"),
        maskOptions: document.getElementById("maskOptions"),
        maskImageGroup: document.getElementById("maskImageGroup"),
        originalPreview: document.getElementById("originalPreview"),
        originalVideoPreview: document.getElementById("originalVideoPreview"),
        processedPreview: document.getElementById("processedPreview"),
        processedVideoPreview: document.getElementById("processedVideoPreview"),
        originalPlaceholder: document.getElementById("originalPlaceholder"),
        processedPlaceholder: document.getElementById("processedPlaceholder"),
        faceOverlay: document.getElementById("faceOverlay"),
        faceList: document.getElementById("faceList"),
        statusBanner: document.getElementById("statusBanner"),
        jobProgressWrap: document.getElementById("jobProgressWrap"),
        jobProgressLabel: document.getElementById("jobProgressLabel"),
        jobProgressPercent: document.getElementById("jobProgressPercent"),
        jobProgressBar: document.getElementById("jobProgressBar"),
        downloadOutput: document.getElementById("downloadOutput"),
        selectAllBtn: document.getElementById("selectAllBtn"),
        clearAllBtn: document.getElementById("clearAllBtn"),
        stepNavUpload: document.getElementById("stepNavUpload"),
        stepNavSelect: document.getElementById("stepNavSelect"),
        stepNavOutput: document.getElementById("stepNavOutput"),
        backToUploadBtn: document.getElementById("backToUploadBtn"),
        toOutputBtn: document.getElementById("toOutputBtn"),
        backToSelectBtn: document.getElementById("backToSelectBtn"),
        selectSubtitle: document.getElementById("selectSubtitle"),
        outputSubtitle: document.getElementById("outputSubtitle"),
        screens: Array.from(document.querySelectorAll(".screen-panel[data-screen]")),
    };

    function runSplashSequence() {
        const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        const splashDuration = reducedMotion ? 150 : 3600;

        window.setTimeout(() => {
            document.body.classList.remove("splash-active");
            document.body.classList.add("splash-complete");

            if (elements.splashScreen) {
                elements.splashScreen.setAttribute("aria-hidden", "true");
            }
        }, splashDuration);
    }

    function detectMediaType(file) {
        if (!file) {
            return "image";
        }
        if (file.type && file.type.startsWith("video/")) {
            return "video";
        }
        const dotIdx = file.name.lastIndexOf(".");
        const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
        return VIDEO_EXTENSIONS.has(ext) ? "video" : "image";
    }

    function setStatus(message) {
        elements.statusBanner.textContent = message;
    }

    function setProgress(visible, percent = 0, label = "") {
        if (!elements.jobProgressWrap) {
            return;
        }
        elements.jobProgressWrap.classList.toggle("hidden", !visible);
        if (!visible) {
            return;
        }
        const clamped = Math.max(0, Math.min(100, Math.round(percent)));
        elements.jobProgressBar.style.width = `${clamped}%`;
        elements.jobProgressPercent.textContent = `${clamped}%`;
        elements.jobProgressLabel.textContent = label || "Processing...";
    }

    function setBusy(busy) {
        state.isBusy = busy;
        elements.uploadAnalyzeBtn.disabled = busy;
        elements.quickAnonymizeBtn.disabled = busy;
        updateActions();
    }

    function canOpenSelect() {
        if (!state.uploadedPath) {
            return false;
        }
        if (state.mediaType === "video" && state.anonymizeAll && state.faces.length === 0) {
            return false;
        }
        return true;
    }

    function canOpenOutput() {
        if (!state.uploadedPath) {
            return false;
        }
        if (state.mediaType === "video" && state.anonymizeAll) {
            return true;
        }
        return state.faces.length > 0 && state.selectedIds.size > 0;
    }

    function updateStepAvailability() {
        elements.stepNavSelect.disabled = state.isBusy || !canOpenSelect();
        elements.stepNavOutput.disabled = state.isBusy || !canOpenOutput();
        elements.toOutputBtn.disabled = state.isBusy || !canOpenOutput();
    }

    function showScreen(screenName) {
        if (screenName === "select" && !canOpenSelect()) {
            return;
        }

        if (screenName === "output" && !canOpenOutput()) {
            return;
        }

        state.activeScreen = screenName;

        elements.screens.forEach((screen) => {
            const isActive = screen.dataset.screen === screenName;
            screen.classList.toggle("screen-panel-active", isActive);
        });

        [elements.stepNavUpload, elements.stepNavSelect, elements.stepNavOutput].forEach((button) => {
            const isActive = button.dataset.screen === screenName;
            button.classList.toggle("active", isActive);
            if (isActive) {
                button.setAttribute("aria-current", "step");
            } else {
                button.removeAttribute("aria-current");
            }
        });

        if (screenName === "select") {
            renderFaceOverlay();
        }
    }

    function updateUploadButtonsForFile(file) {
        const isVideo = detectMediaType(file) === "video";
        elements.uploadAnalyzeBtn.textContent = isVideo ? "Scan & select faces" : "Upload and continue";
        elements.quickAnonymizeBtn.classList.toggle("hidden", !file || !isVideo);
    }

    function updateActions() {
        elements.processBtn.disabled = state.isBusy || !canOpenOutput();
        elements.backToSelectBtn.textContent =
            state.mediaType === "video" && state.anonymizeAll && state.faces.length === 0
                ? "Back to upload"
                : "Back";
        updateStepAvailability();
    }

    function updateModeUI() {
        elements.pixelateOptions.classList.toggle("hidden", state.mode !== "pixelate");
        elements.maskOptions.classList.toggle("hidden", state.mode !== "mask");
        elements.maskImageGroup.classList.toggle(
            "hidden",
            !(state.mode === "mask" && state.maskStyle === "image_overlay")
        );
    }

    function resetProcessedPreview() {
        elements.processedPreview.classList.remove("visible");
        elements.processedPreview.removeAttribute("src");
        elements.processedVideoPreview.pause();
        elements.processedVideoPreview.classList.remove("visible");
        elements.processedVideoPreview.removeAttribute("src");
        elements.processedVideoPreview.load();
        elements.processedPlaceholder.classList.remove("hidden");
        elements.downloadOutput.classList.add("hidden");
        state.outputPath = "";
        updateActions();
    }

    function resetSelectionState() {
        state.activeJobToken += 1;
        state.faces = [];
        state.selectedIds = new Set();
        state.uploadedPath = "";
        state.videoMeta = null;
        state.anonymizeAll = false;
        setProgress(false);
        renderFaceList();
        renderFaceOverlay();
        resetProcessedPreview();
        updateActions();
    }

    function previewLocalFile(file) {
        if (state.localPreviewUrl) {
            URL.revokeObjectURL(state.localPreviewUrl);
            state.localPreviewUrl = "";
        }

        const localUrl = URL.createObjectURL(file);
        state.localPreviewUrl = localUrl;
        const mediaType = detectMediaType(file);
        state.mediaType = mediaType;

        if (mediaType === "video") {
            elements.originalPreview.classList.remove("visible");
            elements.originalPreview.removeAttribute("src");
            elements.originalVideoPreview.src = localUrl;
            elements.originalVideoPreview.classList.add("visible");
            elements.originalVideoPreview.load();
            elements.selectedFile.textContent = `Selected video: ${file.name}`;
        } else {
            elements.originalVideoPreview.pause();
            elements.originalVideoPreview.classList.remove("visible");
            elements.originalVideoPreview.removeAttribute("src");
            elements.originalPreview.src = localUrl;
            elements.originalPreview.classList.add("visible");
            elements.originalPreview.onload = () => renderFaceOverlay();
            elements.selectedFile.textContent = `Selected image: ${file.name}`;
        }

        elements.originalPlaceholder.classList.add("hidden");
        updateUploadButtonsForFile(file);
    }

    function renderFaceList() {
        elements.faceList.innerHTML = "";

        if (state.faces.length === 0) {
            const emptyMessage = state.uploadedPath
                ? `No faces were detected in this ${state.mediaType}.`
                : "Detected faces will show up here after upload.";
            elements.faceList.innerHTML = `<div class="empty-state">${emptyMessage}</div>`;
            return;
        }

        state.faces.forEach((face) => {
            const item = document.createElement("label");
            item.className = "face-item";

            const isVideo = state.mediaType === "video";
            const title = isVideo ? `Person ${face.id + 1}` : `Face ${face.id}`;
            const caption = isVideo
                ? `Appears in ${face.frame_count || 1} frame(s) from ${face.first_seen_sec ?? 0}s`
                : "Anonymize this face in the final image";
            const thumbMarkup =
                isVideo && face.thumbnail_url
                    ? `<img class="face-thumb" src="${face.thumbnail_url}" alt="${title}">`
                    : "";

            item.innerHTML = `
                <div class="face-item-main">
                    ${thumbMarkup}
                    <div class="face-meta">
                        <div class="face-title">${title}</div>
                        <div class="face-caption">${caption}</div>
                    </div>
                </div>
                <div class="face-toggle">
                    <span>Anonymize</span>
                    <input type="checkbox" data-face-id="${face.id}" ${state.selectedIds.has(face.id) ? "checked" : ""}>
                </div>
            `;
            elements.faceList.appendChild(item);
        });
    }

    function renderFaceOverlay() {
        elements.faceOverlay.innerHTML = "";

        if (state.mediaType !== "image" || !state.faces.length || !elements.originalPreview.naturalWidth) {
            return;
        }

        const imageRect = elements.originalPreview.getBoundingClientRect();
        const containerRect = elements.faceOverlay.getBoundingClientRect();
        const scaleX = imageRect.width / elements.originalPreview.naturalWidth;
        const scaleY = imageRect.height / elements.originalPreview.naturalHeight;
        const offsetLeft = imageRect.left - containerRect.left;
        const offsetTop = imageRect.top - containerRect.top;

        state.faces.forEach((face) => {
            const bbox = face.bbox || [];
            const [x, y, w, h] = bbox;
            if (bbox.length !== 4) {
                return;
            }

            const box = document.createElement("div");
            box.className = `face-box ${state.selectedIds.has(face.id) ? "selected" : ""}`;
            box.style.left = `${offsetLeft + x * scaleX}px`;
            box.style.top = `${offsetTop + y * scaleY}px`;
            box.style.width = `${w * scaleX}px`;
            box.style.height = `${h * scaleY}px`;
            box.innerHTML = `<span class="face-badge">Face ${face.id}</span>`;
            elements.faceOverlay.appendChild(box);
        });
    }

    function syncSelectionFromInputs() {
        const checkedIds = Array.from(
            elements.faceList.querySelectorAll('input[type="checkbox"]:checked')
        ).map((input) => Number(input.dataset.faceId));

        state.selectedIds = new Set(checkedIds);
        updateActions();
        renderFaceOverlay();

        if (state.selectedIds.size === 0) {
            setStatus("No faces selected yet. Check at least one face to anonymize before continuing.");
            return;
        }

        setStatus(`${state.selectedIds.size} face(s) marked for anonymization. Continue when you're ready.`);
    }

    async function parseJsonResponse(response, fallbackError) {
        let data = {};
        try {
            data = await response.json();
        } catch (_err) {
            data = {};
        }
        if (!response.ok) {
            throw new Error(data.error || fallbackError);
        }
        return data;
    }

    async function uploadFile(file) {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch("/upload", {
            method: "POST",
            body: formData,
        });
        return parseJsonResponse(response, "Upload failed.");
    }

    function sleep(ms) {
        return new Promise((resolve) => window.setTimeout(resolve, ms));
    }

    async function pollJob(jobId) {
        const token = ++state.activeJobToken;
        setProgress(true, 2, "Queued for processing...");

        while (token === state.activeJobToken) {
            const response = await fetch(`/jobs/${encodeURIComponent(jobId)}`);
            const job = await parseJsonResponse(response, "Could not fetch job status.");

            const pct = typeof job.progress === "number" ? job.progress : 0;
            const msg = job.message || "Processing video...";
            setProgress(true, pct, msg);
            setStatus(msg);

            if (job.status === "completed") {
                setProgress(false);
                return job.result || {};
            }
            if (job.status === "failed") {
                setProgress(false);
                throw new Error(job.error || "Video job failed.");
            }

            await sleep(500);
        }

        throw new Error("Job cancelled.");
    }

    async function uploadAndAnalyze(file) {
        const isVideo = detectMediaType(file) === "video";
        setStatus(isVideo ? "Uploading video for face scan..." : "Uploading image and looking for faces...");

        const uploadData = await uploadFile(file);
        state.uploadedPath = uploadData.filepath;
        state.mediaType = uploadData.media_type || (isVideo ? "video" : "image");
        state.videoMeta = uploadData.metadata || null;
        state.anonymizeAll = false;

        const analyzeResponse = await fetch("/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filepath: state.uploadedPath }),
        });
        let analyzeData = await parseJsonResponse(analyzeResponse, "Analyze failed.");

        if (analyzeResponse.status === 202 && analyzeData.job_id) {
            analyzeData = await pollJob(analyzeData.job_id);
        }

        state.faces = analyzeData.faces || [];
        state.selectedIds = new Set(state.faces.map((face) => face.id));
        renderFaceList();
        renderFaceOverlay();
        updateActions();

        if (state.faces.length === 0) {
            setStatus(
                state.mediaType === "video"
                    ? "No faces were detected in this video."
                    : "No faces were found. Try a clearer image or a tighter crop."
            );
            showScreen("select");
            return;
        }

        const label = state.mediaType === "video" ? "Video scanned" : "Image ready";
        setStatus(`${label}. ${state.faces.length} face(s) detected and selected to anonymize.`);
        showScreen("select");
    }

    async function quickUploadVideo(file) {
        setStatus("Uploading video for quick anonymize-all...");
        const uploadData = await uploadFile(file);
        state.uploadedPath = uploadData.filepath;
        state.mediaType = uploadData.media_type || "video";
        state.videoMeta = uploadData.metadata || null;
        state.anonymizeAll = true;
        state.faces = [];
        state.selectedIds = new Set();
        updateActions();

        const durationNote =
            state.videoMeta && state.videoMeta.duration_seconds
                ? ` (${state.videoMeta.duration_seconds}s)`
                : "";
        setStatus(`Video uploaded${durationNote}. Pick an output style to anonymize all detected faces.`);
        showScreen("output");
    }

    async function ensureMaskImageUploaded() {
        if (!(state.mode === "mask" && state.maskStyle === "image_overlay")) {
            return "";
        }

        const file = elements.maskImageFile.files[0];
        if (!file) {
            throw new Error("Choose an overlay image for the mask mode.");
        }

        if (state.maskImagePath) {
            return state.maskImagePath;
        }

        elements.maskImageStatus.textContent = "Uploading overlay image...";
        const uploadData = await uploadFile(file);
        state.maskImagePath = uploadData.filepath;
        elements.maskImageStatus.textContent = `Overlay image: ${file.name}`;
        return state.maskImagePath;
    }

    async function processMedia() {
        const isVideo = state.mediaType === "video";
        setStatus(
            isVideo
                ? state.anonymizeAll
                    ? "Starting video anonymization for all faces..."
                    : `Starting video anonymization for ${state.selectedIds.size} selected face(s)...`
                : `Creating output for ${state.selectedIds.size} selected face(s)...`
        );

        const maskImagePath = await ensureMaskImageUploaded();

        const response = await fetch("/process", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                filepath: state.uploadedPath,
                anonymize_ids: Array.from(state.selectedIds),
                anonymize_all: state.anonymizeAll,
                mode: state.mode,
                options: {
                    pixelate_style: state.pixelateStyle,
                    mask_style: state.maskStyle,
                    mask_image_path: maskImagePath,
                },
            }),
        });
        let data = await parseJsonResponse(response, "Processing failed.");

        if (response.status === 202 && data.job_id) {
            data = await pollJob(data.job_id);
        }

        const outputName = data.output_file || data.output || "";
        state.outputPath = outputName;
        const filename = outputName.split(/[\\/]/).pop();
        const outputUrl = data.output_url || `/output/${encodeURIComponent(filename)}`;

        if (isVideo) {
            elements.processedPreview.classList.remove("visible");
            elements.processedPreview.removeAttribute("src");
            elements.processedVideoPreview.src = outputUrl;
            elements.processedVideoPreview.classList.add("visible");
            elements.processedVideoPreview.load();
            elements.downloadOutput.textContent = "Download video";
        } else {
            elements.processedVideoPreview.pause();
            elements.processedVideoPreview.classList.remove("visible");
            elements.processedVideoPreview.removeAttribute("src");
            elements.processedPreview.src = outputUrl;
            elements.processedPreview.classList.add("visible");
            elements.downloadOutput.textContent = "Download image";
        }

        elements.processedPlaceholder.classList.add("hidden");
        elements.downloadOutput.href = outputUrl;
        elements.downloadOutput.setAttribute("download", filename);
        elements.downloadOutput.classList.remove("hidden");

        setStatus(
            isVideo
                ? "Video ready. Preview it here (with audio) or download the MP4."
                : "Output ready. Preview it here or download the image."
        );
        updateActions();
    }

    function initEvents() {
        elements.imageFile.addEventListener("change", () => {
            const file = elements.imageFile.files[0];
            if (!file) {
                elements.selectedFile.textContent = "No file selected yet.";
                updateUploadButtonsForFile(null);
                resetSelectionState();
                showScreen("upload");
                return;
            }

            resetSelectionState();
            previewLocalFile(file);
            const isVideo = detectMediaType(file) === "video";
            setStatus(
                isVideo
                    ? "Video selected. Scan & select faces, or use Quick anonymize all."
                    : "Preview updated. Upload the image when you're ready."
            );
            showScreen("upload");
        });

        elements.modeSelect.addEventListener("change", () => {
            state.mode = elements.modeSelect.value;
            updateModeUI();
            resetProcessedPreview();
        });

        elements.pixelateStyle.addEventListener("change", () => {
            state.pixelateStyle = elements.pixelateStyle.value;
            resetProcessedPreview();
        });

        elements.maskStyle.addEventListener("change", () => {
            state.maskStyle = elements.maskStyle.value;
            updateModeUI();
            resetProcessedPreview();
        });

        elements.maskImageFile.addEventListener("change", async () => {
            const file = elements.maskImageFile.files[0];
            state.maskImagePath = "";

            if (!file) {
                elements.maskImageStatus.textContent = "No overlay image selected.";
                resetProcessedPreview();
                return;
            }

            elements.maskImageStatus.textContent = `Uploading overlay image: ${file.name}`;
            resetProcessedPreview();

            try {
                const uploadData = await uploadFile(file);
                state.maskImagePath = uploadData.filepath;
                elements.maskImageStatus.textContent = `Overlay image uploaded: ${file.name}`;
                setStatus("Overlay image uploaded. Create output when you're ready.");
            } catch (error) {
                elements.maskImageStatus.textContent = `Overlay upload failed: ${file.name}`;
                setStatus(error.message);
            }
        });

        elements.uploadForm.addEventListener("submit", async (event) => {
            event.preventDefault();

            const file = elements.imageFile.files[0];
            if (!file) {
                setStatus("Please choose an image or video before uploading.");
                return;
            }

            previewLocalFile(file);
            resetProcessedPreview();

            try {
                setBusy(true);
                await uploadAndAnalyze(file);
            } catch (error) {
                setProgress(false);
                setStatus(error.message);
            } finally {
                setBusy(false);
            }
        });

        elements.quickAnonymizeBtn.addEventListener("click", async () => {
            const file = elements.imageFile.files[0];
            if (!file || detectMediaType(file) !== "video") {
                setStatus("Select a video file to use Quick anonymize all.");
                return;
            }

            previewLocalFile(file);
            resetProcessedPreview();

            try {
                setBusy(true);
                await quickUploadVideo(file);
            } catch (error) {
                setProgress(false);
                setStatus(error.message);
            } finally {
                setBusy(false);
            }
        });

        elements.processBtn.addEventListener("click", async () => {
            if (!canOpenOutput()) {
                setStatus("Select at least one face to anonymize before creating output.");
                return;
            }

            try {
                setBusy(true);
                await processMedia();
            } catch (error) {
                setProgress(false);
                setStatus(error.message);
            } finally {
                setBusy(false);
            }
        });

        elements.faceList.addEventListener("change", (event) => {
            if (event.target.matches('input[type="checkbox"]')) {
                syncSelectionFromInputs();
            }
        });

        elements.selectAllBtn.addEventListener("click", () => {
            state.selectedIds = new Set(state.faces.map((face) => face.id));
            renderFaceList();
            updateActions();
            renderFaceOverlay();
            setStatus(`All ${state.selectedIds.size} face(s) marked for anonymization.`);
        });

        elements.clearAllBtn.addEventListener("click", () => {
            state.selectedIds = new Set();
            renderFaceList();
            updateActions();
            renderFaceOverlay();
            setStatus("Selection cleared. Check the faces you want to anonymize.");
        });

        elements.stepNavUpload.addEventListener("click", () => showScreen("upload"));
        elements.stepNavSelect.addEventListener("click", () => showScreen("select"));
        elements.stepNavOutput.addEventListener("click", () => showScreen("output"));
        elements.backToUploadBtn.addEventListener("click", () => showScreen("upload"));
        elements.backToSelectBtn.addEventListener("click", () => {
            if (canOpenSelect()) {
                showScreen("select");
            } else {
                showScreen("upload");
            }
        });
        elements.toOutputBtn.addEventListener("click", () => {
            if (!canOpenOutput()) {
                setStatus("Select at least one detected face to anonymize before continuing.");
                return;
            }
            showScreen("output");
            setStatus("Choose an output style, then create the final output.");
        });

        window.addEventListener("resize", renderFaceOverlay);
        elements.originalPreview.addEventListener("load", renderFaceOverlay);
    }

    function init() {
        runSplashSequence();
        renderFaceList();
        updateUploadButtonsForFile(null);
        updateActions();
        updateModeUI();
        showScreen("upload");
        setStatus("Choose an image or video to begin.");
        initEvents();
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
