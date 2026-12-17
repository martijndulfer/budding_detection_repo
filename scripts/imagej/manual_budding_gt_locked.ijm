// manual_budding_gt_locked.ijm
//
// Locked four-stage manual budding ground-truth workflow for Fiji/ImageJ.
// Implements the scientifically relevant behaviour of:
//   bud_annotation.ijm                         (buds ONLY — no cytokinesis/death/washed)
//   annotate_mother_centroids_from_bud_csv.ijm
//   propagate_existing_bud_mother_rois.ijm
//   mark_mother_ranker_scope_from_propagated_long.ijm
//   bud_like_exclusion_annotation.ijm           (optional during Stage 1)
//
// This file is ADDITIVE. It does not modify or replace the original macros.
//
// Stage lock (cannot skip ahead):
//   0  Setup brightfield channel  → working single-channel copy
//   1  Budding-event discovery   → early_manual_buds.csv (+ optional exclusions)
//   2  Mother assignment         → mother_centroid_annotations.csv
//   3  ROI propagation           → bud_mother_rois_propagated_long.csv
//   4  QC / mother-ranker scope  → annotation_status on the long CSV
//
// Frame convention: 1-based (first movie slice = t 1), matching the pipeline.
// Channel convention in dialogs: 1-based ImageJ (channel 1 = pipeline index 0).
//
// Install: Plugins > Macros > Install… → this file
// Start:   Plugins > Macros → Locked GT: 0 Start / resume workflow

// ---------------- GLOBAL STATE ----------------
var stage = 1;                 // 1..4 after setup
var cell = 0;                  // optional legacy Cell field (manual; not auto-incremented per bud)
var channels = 1;              // channels in the opened movie (detected / confirmed)
var brightfieldChannel = 1;    // 1-based ImageJ channel used for annotation
var budRadius = 8;
var defaultMotherRadius = 10;
var zeroBasedFrames = false;
var frameBefore = 3;           // mother/propagate: t-3
var frameAfter = 5;            // ImageJ historical mother window t+5
var requiredMotherStatus = "mother_anchored";
var scopeIn = "mother_anchored";
var scopeOut = "out_of_scope_mother_ranker";

var moviePath = "";
var originalTitle = "";        // multi-channel source movie
var movieTitle = "";           // working brightfield copy used by stages 1–4
var bfCopyPath = "";           // optional saved TIFF of the BF copy
var outDir = "";
var budsCsvPath = "";
var motherCsvPath = "";
var longCsvPath = "";
var exclusionsCsvPath = "";
var nextExclusionId = 1;
var bfSetupDone = false;

var motherLines = newArray(0); // cached CSV lines for stages 2–4
var motherHeader = "";

// Enter-to-accept while a guided frame loop is waiting (propagate / mother).
var waitingForAccept = false;
var acceptPending = false;

// ============================================================
// ENTRY / NAVIGATION
// ============================================================

macro "Locked GT: 0 Start / resume workflow" {
	ensureMovieOpen();
	Dialog.create("Manual budding GT — locked workflow");
	Dialog.addMessage(
		"Required order:\n" +
		"  0 Setup BF channel → 1 Buds → 2 Mothers → 3 Propagate → 4 QC\n\n" +
		"Setup extracts a single-channel brightfield copy; all later stages\n" +
		"use that copy only (original multi-channel movie is left alone).\n" +
		"Bud stage keeps ONLY budding-event clicks."
	);
	Dialog.addCheckbox("Run brightfield channel setup first", true);
	Dialog.addNumber("Resume annotation stage (1-4)", stage);
	Dialog.addString("Output directory", suggestOutDir(), 60);
	Dialog.addNumber("Default bud radius (px)", budRadius);
	Dialog.addNumber("Default mother radius (px)", defaultMotherRadius);
	Dialog.addNumber("Legacy Cell value", cell);
	Dialog.show();
	doSetup = Dialog.getCheckbox();
	stage = round(Dialog.getNumber());
	if (stage < 1) stage = 1;
	if (stage > 4) stage = 4;
	outDir = Dialog.getString();
	if (!endsWith(outDir, File.separator)) outDir = outDir + File.separator;
	budRadius = Dialog.getNumber();
	defaultMotherRadius = Dialog.getNumber();
	cell = round(Dialog.getNumber());
	initOutputPaths();

	if (doSetup || !bfSetupDone) {
		runBrightfieldSetup();
	} else {
		// Resume: require the active window to be the BF working copy.
		movieTitle = getTitle();
		if (indexOf(movieTitle, "_brightfield") < 0) {
			ok = getBoolean(
				"Active image is not a '_brightfield' copy:\n" + movieTitle +
				"\n\nRun brightfield setup now?"
			);
			if (ok) runBrightfieldSetup();
			else bfSetupDone = true;
		} else bfSetupDone = true;
	}
	if (!bfSetupDone) exit("Brightfield setup was cancelled.");

	selectWindow(movieTitle);
	showStageBanner();
	if (stage == 1) {
		run("Clear Results");
		selectWindow(movieTitle);
		// Select the custom bud tool so clicks register immediately (no separate [a]).
		setTool("Locked GT Bud Tool");
		showMessage(
			"Stage 1 — Buds",
			"Location + first frame only (no ROI drawing).\n\n" +
			"Working stack (brightfield copy):\n" + movieTitle + "\n\n" +
			"Scrub to the first frame where the bud appears, then click it.\n" +
			"That stores only x, y, t.\n\n" +
			"  Click or Ctrl+click  = record bud at cursor (x, y, frame)\n" +
			"  [a]                  = same as click\n" +
			"  [u]                  = undo last bud row\n" +
			"  [n]                  = mark NOT a bud (exclusion)\n" +
			"  [s]                  = settings\n" +
			"  [f]                  = FINISH buds → unlock mothers\n\n" +
			"Use the blue Locked GT Bud Tool in the toolbar.\n" +
			"Will write:\n" + budsCsvPath
		);
	} else if (stage == 2) {
		runMotherStage();
	} else if (stage == 3) {
		runPropagateStage();
	} else {
		runQcStage();
	}
}

macro "Locked GT: Setup brightfield channel" {
	ensureMovieOpen();
	if (outDir == "") {
		outDir = suggestOutDir();
		if (!endsWith(outDir, File.separator)) outDir = outDir + File.separator;
	}
	initOutputPaths();
	runBrightfieldSetup();
	if (bfSetupDone) {
		showMessage(
			"Brightfield ready",
			"Working copy:\n" + movieTitle + "\n\n" +
			"Saved (if chosen):\n" + bfCopyPath + "\n\n" +
			"Continue with: Locked GT: 0 Start / resume workflow"
		);
	}
}

macro "Locked GT: Show status [h]" {
	showStageBanner();
	help =
		"Annotation stage " + stage + " / 4\n" +
		"Original: " + originalTitle + "\n" +
		"BF channel (1-based): " + brightfieldChannel + "\n" +
		"Working BF copy: " + movieTitle + "\n" +
		"Out: " + outDir + "\n\n" +
		"Shortcuts (stage-gated):\n" +
		"  click / Ctrl+click on Bud Tool = add bud (stage 1)\n" +
		"  [h] status/help\n" +
		"  [a] add bud at cursor (stage 1)\n" +
		"  [u] undo last bud (stage 1)\n" +
		"  [n] not-a-bud exclusion (stage 1)\n" +
		"  [enter] accept current mother/propagate frame\n" +
		"  [f] finish current stage / continue\n" +
		"  [s] settings\n";
	showMessage("Locked GT help", help);
}

macro "Locked GT: Settings [s]" {
	Dialog.create("Locked GT settings");
	Dialog.addNumber("Legacy Cell", cell);
	Dialog.addNumber("Bud radius", budRadius);
	Dialog.addNumber("Mother radius", defaultMotherRadius);
	Dialog.addNumber("Propagate frames before (t-)", frameBefore);
	Dialog.addNumber("Propagate frames after (t+)", frameAfter);
	Dialog.addString("Output directory", outDir, 60);
	Dialog.show();
	cell = round(Dialog.getNumber());
	budRadius = Dialog.getNumber();
	defaultMotherRadius = Dialog.getNumber();
	frameBefore = round(Dialog.getNumber());
	frameAfter = round(Dialog.getNumber());
	outDir = Dialog.getString();
	if (!endsWith(outDir, File.separator)) outDir = outDir + File.separator;
	initOutputPaths();
	showStatus("Settings updated. Cell=" + cell + " stage=" + stage);
}

// ============================================================
// STAGE 1 — BUDS ONLY (+ optional exclusions)
// ============================================================

macro "Locked GT Bud Tool -C00a-o4499" {
	// Bud registration is Stage 1 only. Outside stage 1, ignore clicks quietly so
	// mother/propagate drawing is not interrupted by lock dialogs.
	if (stage != 1) {
		showStatus("Bud tool inactive — buds are only registered in Stage 1.");
		exit();
	}
	getCursorLoc(x, y, t, flags);
	// flags: CTRL=2 (and CTRL_DOWN=128 on some JVMs). Both plain and Ctrl+click add.
	addBudAtCursor(x, y, t);
}

macro "Locked GT: Add bud [a]" {
	if (stage != 1) {
		showStatus("Add bud [a] only in Stage 1.");
		exit();
	}
	getCursorLoc(x, y, t, flags);
	addBudAtCursor(x, y, t);
}

macro "Locked GT: Undo last bud [u]" {
	if (stage != 1) {
		showStatus("Undo bud only in Stage 1.");
		exit();
	}
	if (nResults <= 0) {
		showStatus("No bud rows to undo.");
		exit();
	}
	Table.deleteRow(nResults - 1);
	updateResults;
	showStatus("Removed last bud row. Remaining=" + nResults);
}

macro "Locked GT: Not a bud [n]" {
	if (stage != 1) {
		showStatus("Not-a-bud only in Stage 1.");
		exit();
	}
	getCursorLoc(x, y, t, flags);
	addExclusionResult(x, y, t + 1);
}

macro "Locked GT: Undo last exclusion" {
	if (stage != 1) {
		showStatus("Undo exclusion only in Stage 1.");
		exit();
	}
	undoLastExclusion();
}

macro "Locked GT: Finish stage / continue [f]" {
	ensureMovieOpen();
	if (stage == 1) finishBudsStage();
	else if (stage == 2) showMessage("Stage 2 runs as a guided loop. Use Start/resume if interrupted.");
	else if (stage == 3) showMessage("Stage 3 runs as a guided loop. Use Start/resume if interrupted.");
	else if (stage == 4) showMessage("Stage 4 runs as a guided loop. Use Start/resume if interrupted.");
}

// Accept the current guided-frame prompt while wait() is polling.
// Prefer this when the image has focus; waitForAccept also falls back to OK dialog.
macro "Locked GT: Accept [enter]" {
	if (waitingForAccept) acceptPending = true;
}

function finishBudsStage() {
	if (nResults <= 0) {
		showMessage("Stage 1 incomplete", "Annotate at least one budding event before finishing.");
		return;
	}
	nBud = countBudRows();
	if (nBud <= 0) {
		showMessage("Stage 1 incomplete", "No Event=Bud rows found.");
		return;
	}
	ok = getBoolean(
		"Finish Stage 1?\n\n" +
		"Budding events: " + nBud + "\n" +
		"Write early buds CSV and unlock Stage 2 (mothers).\n\n" +
		budsCsvPath
	);
	if (!ok) return;
	writeEarlyBudsCsv(budsCsvPath);
	writeExclusionsCsv(exclusionsCsvPath);
	stage = 2;
	// Leave the bud tool so Stage 2 clicks draw mother ovals, not bud events.
	setTool("oval");
	run("Select None");
	run("Remove Overlay");
	showStageBanner();
	showMessage(
		"Stage 1 complete",
		"Wrote:\n" + budsCsvPath + "\n" + exclusionsCsvPath +
		"\n\nBud registration is locked.\nStarting Stage 2 — Mother assignment."
	);
	runMotherStage();
}

function addBudAtCursor(x, y, tStack) {
	// Match bud_annotation.ijm: getCursorLoc t is 0-based; stored t is 1-based.
	// Stage 1 only records location + first frame — no ROI oval to draw/edit.
	selectWindow(movieTitle);
	tFrame = tStack + 1;
	if (tFrame < 1) tFrame = 1;
	addBudResult(x, y, tFrame);
	showStatus("Bud @(" + d2s(x,1) + "," + d2s(y,1) + ") t=" + tFrame + "  n=" + nResults);
}

function addBudResult(x, y, tFrame) {
	row = nResults;
	setResult("Event", row, "Bud");
	setResult("Cell", row, cell);
	setResult("x", row, x);
	setResult("y", row, y);
	setResult("t", row, tFrame);
	// Keep Results in click order for mother stage (do not re-sort by Cell).
	Table.sort("t");
	updateResults;
	showStatus("Bud Cell=" + cell + " @(" + d2s(x,1) + "," + d2s(y,1) + ") t=" + tFrame + "  n=" + nResults);
}

function countBudRows() {
	n = 0;
	for (r = 0; r < nResults; r++) {
		if (getResultString("Event", r) == "Bud") n++;
	}
	return n;
}

function writeEarlyBudsCsv(path) {
	f = File.open(path);
	print(f, "Event,Cell,x,y,t");
	for (r = 0; r < nResults; r++) {
		if (getResultString("Event", r) != "Bud") continue;
		line = "Bud," + getResult("Cell", r) + "," + getResult("x", r) + "," +
			getResult("y", r) + "," + getResult("t", r);
		print(f, line);
	}
	File.close(f);
}

// Exclusions use a separate Results-like table stored in a string buffer file incrementally.
var exclusionBuffer = " ,Event,Category,x,y,t\n";
var exclusionCount = 0;

function addExclusionResult(x, y, tFrame) {
	exclusionBuffer = exclusionBuffer + nextExclusionId + ",NotABud,not_a_bud," +
		x + "," + y + "," + tFrame + "\n";
	nextExclusionId++;
	exclusionCount++;
	showStatus("Exclusion not_a_bud @(" + x + "," + y + ") t=" + tFrame + " n=" + exclusionCount);
}

function undoLastExclusion() {
	if (exclusionCount <= 0) {
		showStatus("No exclusions to undo.");
		return;
	}
	// Rebuild buffer without last data line
	lines = split(exclusionBuffer, "\n");
	out = lines[0] + "\n";
	keep = 0;
	for (i = 1; i < lines.length; i++) {
		if (trim(lines[i]) == "") continue;
		keep++;
	}
	// keep-1 data lines
	written = 0;
	for (i = 1; i < lines.length; i++) {
		if (trim(lines[i]) == "") continue;
		if (written < keep - 1) {
			out = out + lines[i] + "\n";
			written++;
		}
	}
	exclusionBuffer = out;
	exclusionCount = written;
	if (nextExclusionId > 1) nextExclusionId--;
	showStatus("Undid exclusion. Remaining=" + exclusionCount);
}

function writeExclusionsCsv(path) {
	File.saveString(exclusionBuffer, path);
}

// ============================================================
// STAGE 2 — MOTHERS (from annotate_mother_centroids_from_bud_csv.ijm)
// ============================================================

function runMotherStage() {
	// Logic mirrors annotate_mother_centroids_from_bud_csv.ijm on the BF working copy.
	if (stage != 2) {
		showMessage("Locked", "Mother stage is locked until Stage 1 is finished.");
		return;
	}
	selectWorkingBrightfield();
	if (!File.exists(budsCsvPath)) {
		showMessage("Missing buds CSV", "Expected:\n" + budsCsvPath + "\nFinish Stage 1 first.");
		return;
	}
	selectWindow(movieTitle);
	setTool("oval");
	run("Select None");
	totalSlices = nSlices();

	csv = File.openAsString(budsCsvPath);
	csv = replace(csv, "\r\n", "\n");
	csv = replace(csv, "\r", "\n");
	lines = split(csv, "\n");
	if (lines.length < 2) {
		showMessage("Buds CSV empty", budsCsvPath);
		return;
	}
	header = lines[0];
	headers = split(header, ",");
	eventCol = findColumn(headers, "Event");
	xCol = findColumn(headers, "x");
	yCol = findColumn(headers, "y");
	tCol = findColumn(headers, "t");
	if (xCol < 0 || yCol < 0 || tCol < 0) {
		exit("Buds CSV must contain x,y,t");
	}

	out = header;
	out = out + ",anchor_index,mother_x,mother_y,mother_frame,mother_roi_x,mother_roi_y,mother_roi_w,mother_roi_h,mother_radius_px,mother_status\n";

	nAnnotated = 0;
	nSkipped = 0;

	for (i = 1; i < lines.length; i++) {
		line = trim(lines[i]);
		if (line == "") continue;
		fields = split(line, ",");
		if (fields.length <= xCol || fields.length <= yCol || fields.length <= tCol) {
			print("Skipping malformed row " + i + ": " + line);
			continue;
		}
		eventName = "";
		if (eventCol >= 0 && fields.length > eventCol) eventName = fields[eventCol];
		if (eventCol >= 0 && eventName != "Bud") continue;

		budX = parseFloat(fields[xCol]);
		budY = parseFloat(fields[yCol]);
		t = parseFloat(fields[tCol]);
		if (isNaN(budX) || isNaN(budY) || isNaN(t)) {
			print("Skipping invalid row " + i + ": " + line);
			continue;
		}

		frame = round(t);
		imageJFrame = frame;
		if (zeroBasedFrames) imageJFrame = frame + 1;
		if (imageJFrame < 1) imageJFrame = 1;
		if (imageJFrame > totalSlices) imageJFrame = totalSlices;

		selectWindow(movieTitle);
		setSlice(imageJFrame);

		// Same overlay path as annotate_mother_centroids_from_bud_csv.ijm
		run("Remove Overlay");
		makeOval(budX - budRadius, budY - budRadius, 2 * budRadius, 2 * budRadius);
		run("Add Selection...");
		run("Select None");
		setTool("oval");

		msg = "STAGE 2 — Mother assignment\n";
		msg = msg + "Bud anchor row: " + i + "\n";
		msg = msg + "Bud frame t = " + frame + "\n";
		msg = msg + "ImageJ slice = " + imageJFrame + "\n";
		msg = msg + "Bud x = " + d2s(budX, 1) + ", y = " + d2s(budY, 1) + "\n\n";
		msg = msg + "Yellow circle = Stage-1 bud click.\n";
		msg = msg + "Draw a small ROI around the MOTHER centroid.\n";
		msg = msg + "You can move a few frames with the stack slider if needed.\n";
		msg = msg + "Then press ENTER or OK.\n";
		msg = msg + "No ROI = skipped.";
		waitForUser("Mother annotation", msg);

		motherSlice = getSliceNumber();
		motherFrame = motherSlice;
		if (zeroBasedFrames) motherFrame = motherSlice - 1;
		hasRoi = selectionType() != -1;

		if (hasRoi) {
			getSelectionBounds(rx, ry, rw, rh);
			if (rw <= 0) rw = 1;
			if (rh <= 0) rh = 1;
			motherX = rx + rw / 2;
			motherY = ry + rh / 2;
			motherRadius = maxOf(defaultMotherRadius, 0.5 * maxOf(rw, rh));
			status = "mother_anchored";
			nAnnotated++;
		} else {
			motherX = "";
			motherY = "";
			motherFrame = "";
			rx = "";
			ry = "";
			rw = "";
			rh = "";
			motherRadius = "";
			status = "skipped";
			nSkipped++;
		}

		out = out + line;
		out = out + "," + i;
		out = out + "," + motherX + "," + motherY + "," + motherFrame;
		out = out + "," + rx + "," + ry + "," + rw + "," + rh;
		out = out + "," + motherRadius + "," + status + "\n";
		run("Select None");
		File.saveString(out, motherCsvPath);
		print("Mother row " + i + " status=" + status);
	}

	File.saveString(out, motherCsvPath);
	stage = 3;
	showStageBanner();
	showMessage(
		"Stage 2 complete",
		"Annotated: " + nAnnotated + "\nSkipped: " + nSkipped +
		"\n\nWrote:\n" + motherCsvPath +
		"\n\nStarting Stage 3 — Propagation."
	);
	runPropagateStage();
}

// ============================================================
// STAGE 3 — PROPAGATE (from propagate_existing_bud_mother_rois.ijm)
// ============================================================

function runPropagateStage() {
	// Logic mirrors propagate_existing_bud_mother_rois.ijm on the BF working copy.
	if (stage != 3) {
		showMessage("Locked", "Propagation is locked until Stage 2 is finished.");
		return;
	}
	selectWorkingBrightfield();
	if (!File.exists(motherCsvPath)) {
		showMessage("Missing mother CSV", motherCsvPath);
		return;
	}
	selectWindow(movieTitle);
	setTool("oval");
	totalSlices = nSlices();
	run("ROI Manager...");
	roiManager("Reset");

	csv = File.openAsString(motherCsvPath);
	csv = replace(csv, "\r\n", "\n");
	csv = replace(csv, "\r", "\n");
	lines = split(csv, "\n");
	if (lines.length < 2) {
		showMessage("Mother CSV empty", motherCsvPath);
		return;
	}
	header = lines[0];
	headers = split(header, ",");

	eventCol = findColumn(headers, "Event");
	xCol = findColumn(headers, "x");
	yCol = findColumn(headers, "y");
	tCol = findColumn(headers, "t");
	motherXCol = findColumn(headers, "mother_x");
	motherYCol = findColumn(headers, "mother_y");
	motherRoiXCol = findColumn(headers, "mother_roi_x");
	motherRoiYCol = findColumn(headers, "mother_roi_y");
	motherRoiWCol = findColumn(headers, "mother_roi_w");
	motherRoiHCol = findColumn(headers, "mother_roi_h");
	motherRadiusCol = findColumn(headers, "mother_radius_px");
	motherStatusCol = findColumn(headers, "mother_status");

	if (xCol < 0 || yCol < 0 || tCol < 0) {
		exit("CSV must contain at least x, y, t columns.");
	}
	if (motherRoiXCol < 0 || motherRoiYCol < 0 || motherRoiWCol < 0 || motherRoiHCol < 0) {
		if (motherXCol < 0 || motherYCol < 0) {
			exit("CSV needs either mother_roi_x/y/w/h or mother_x/mother_y columns.");
		}
	}

	out = header;
	out = out + ",source_row_index";
	out = out + ",anchor_t";
	out = out + ",annotated_frame";
	out = out + ",annotated_slice";
	out = out + ",bud_x_frame";
	out = out + ",bud_y_frame";
	out = out + ",bud_roi_x";
	out = out + ",bud_roi_y";
	out = out + ",bud_roi_w";
	out = out + ",bud_roi_h";
	out = out + ",bud_radius_px";
	out = out + ",bud_status";
	out = out + ",mother_x_frame";
	out = out + ",mother_y_frame";
	out = out + ",mother_roi_x_frame";
	out = out + ",mother_roi_y_frame";
	out = out + ",mother_roi_w_frame";
	out = out + ",mother_roi_h_frame";
	out = out + ",mother_radius_px_frame";
	out = out + ",mother_status_frame";
	out = out + "\n";

	nEvents = 0;
	nRows = 0;
	nSkipped = 0;

	for (i = 1; i < lines.length; i++) {
		line = trim(lines[i]);
		if (line == "") continue;
		fields = split(line, ",");

		if (fields.length <= xCol || fields.length <= yCol || fields.length <= tCol) {
			print("Skipping malformed row " + i + ": " + line);
			continue;
		}
		if (eventCol >= 0 && fields.length > eventCol) {
			if (fields[eventCol] != "Bud") continue;
		}
		if (requiredMotherStatus != "" && motherStatusCol >= 0 && fields.length > motherStatusCol) {
			if (fields[motherStatusCol] != requiredMotherStatus) {
				nSkipped = nSkipped + 1;
				continue;
			}
		}

		budX = parseFloat(fields[xCol]);
		budY = parseFloat(fields[yCol]);
		t = parseFloat(fields[tCol]);
		if (isNaN(budX) || isNaN(budY) || isNaN(t)) {
			print("Skipping invalid bud row " + i + ": " + line);
			continue;
		}

		useRoi = 0;
		if (motherRoiXCol >= 0 && motherRoiYCol >= 0 && motherRoiWCol >= 0 && motherRoiHCol >= 0) {
			if (fields.length > motherRoiHCol) {
				mrx0 = parseFloat(fields[motherRoiXCol]);
				mry0 = parseFloat(fields[motherRoiYCol]);
				mrw0 = parseFloat(fields[motherRoiWCol]);
				mrh0 = parseFloat(fields[motherRoiHCol]);
				if (!isNaN(mrx0) && !isNaN(mry0) && !isNaN(mrw0) && !isNaN(mrh0)) {
					useRoi = 1;
				}
			}
		}

		if (useRoi == 1) {
			if (mrw0 <= 0) mrw0 = 1;
			if (mrh0 <= 0) mrh0 = 1;
			lastMotherX = mrx0 + mrw0 / 2;
			lastMotherY = mry0 + mrh0 / 2;
			lastMotherR = 0.5 * maxOf(mrw0, mrh0);
			if (lastMotherR <= 0) lastMotherR = defaultMotherRadius;
		} else {
			if (motherXCol < 0 || motherYCol < 0 || fields.length <= motherYCol) {
				print("Skipping row " + i + ": no mother ROI or centroid.");
				continue;
			}
			lastMotherX = parseFloat(fields[motherXCol]);
			lastMotherY = parseFloat(fields[motherYCol]);
			if (isNaN(lastMotherX) || isNaN(lastMotherY)) {
				print("Skipping row " + i + ": invalid mother centroid.");
				continue;
			}
			lastMotherR = defaultMotherRadius;
			if (motherRadiusCol >= 0 && fields.length > motherRadiusCol) {
				tmpR = parseFloat(fields[motherRadiusCol]);
				if (!isNaN(tmpR) && tmpR > 0) lastMotherR = tmpR;
			}
		}
		if (lastMotherR < 1) lastMotherR = defaultMotherRadius;

		nEvents = nEvents + 1;
		anchorFrame = round(t);
		lastBudX = budX;
		lastBudY = budY;
		lastBudR = budRadius;
		startFrame = anchorFrame - frameBefore;
		endFrame = anchorFrame + frameAfter;

		for (f = startFrame; f <= endFrame; f++) {
			imageJFrame = f;
			if (zeroBasedFrames) imageJFrame = f + 1;
			if (imageJFrame < 1 || imageJFrame > totalSlices) {
				continue;
			}

			selectWindow(movieTitle);
			setSlice(imageJFrame);
			run("Remove Overlay");
			roiManager("Reset");

			hasBudRoi = 0;
			// Bud ROI only from birth onward (same as original propagate macro).
			if (f >= anchorFrame) {
				makeOval(lastBudX - lastBudR, lastBudY - lastBudR, 2 * lastBudR, 2 * lastBudR);
				roiManager("Add");
				roiManager("Select", 0);
				roiManager("Rename", "bud");
				hasBudRoi = 1;
			}

			motherIndex = 0;
			if (hasBudRoi == 1) motherIndex = 1;

			makeOval(lastMotherX - lastMotherR, lastMotherY - lastMotherR, 2 * lastMotherR, 2 * lastMotherR);
			roiManager("Add");
			roiManager("Select", motherIndex);
			roiManager("Rename", "mother");
			roiManager("Show All");
			roiManager("Select", motherIndex);
			setTool("oval");

			msg = "STAGE 3 — Propagate ROIs\n";
			msg = msg + "Source row " + i + "\n";
			msg = msg + "Birth frame t = " + anchorFrame + "\n";
			msg = msg + "Current frame = " + f + "\n";
			msg = msg + "ImageJ slice = " + imageJFrame + "\n\n";
			msg = msg + "ROIs are preloaded from your existing annotation.\n";
			msg = msg + "Adjust only if needed.\n\n";
			msg = msg + "ROI Manager entries:\n";
			if (hasBudRoi == 1) msg = msg + "  0 = bud\n";
			msg = msg + "  " + motherIndex + " = mother\n\n";
			msg = msg + "Press ENTER or OK to save this frame.";
			waitForUser("Adjust preloaded ROIs", msg);

			budXFrame = "";
			budYFrame = "";
			brx = "";
			bry = "";
			brw = "";
			brh = "";
			budRFrame = "";
			budStatus = "not_saved_pre_birth";

			motherXFrame = "";
			motherYFrame = "";
			mrx = "";
			mry = "";
			mrw = "";
			mrh = "";
			motherRFrame = "";
			motherStatusFrame = "missing";

			if (hasBudRoi == 1 && roiManager("count") >= 1) {
				roiManager("Select", 0);
				if (selectionType() != -1) {
					getSelectionBounds(brx, bry, brw, brh);
					if (brw <= 0) brw = 1;
					if (brh <= 0) brh = 1;
					budXFrame = brx + brw / 2;
					budYFrame = bry + brh / 2;
					budRFrame = 0.5 * maxOf(brw, brh);
					budStatus = "bud_roi";
					lastBudX = budXFrame;
					lastBudY = budYFrame;
					lastBudR = budRFrame;
				}
			}

			if (roiManager("count") > motherIndex) {
				roiManager("Select", motherIndex);
				if (selectionType() != -1) {
					getSelectionBounds(mrx, mry, mrw, mrh);
					if (mrw <= 0) mrw = 1;
					if (mrh <= 0) mrh = 1;
					motherXFrame = mrx + mrw / 2;
					motherYFrame = mry + mrh / 2;
					motherRFrame = 0.5 * maxOf(mrw, mrh);
					motherStatusFrame = "mother_roi";
					lastMotherX = motherXFrame;
					lastMotherY = motherYFrame;
					lastMotherR = motherRFrame;
				}
			}

			out = out + line;
			out = out + "," + i;
			out = out + "," + anchorFrame;
			out = out + "," + f;
			out = out + "," + imageJFrame;
			out = out + "," + budXFrame;
			out = out + "," + budYFrame;
			out = out + "," + brx;
			out = out + "," + bry;
			out = out + "," + brw;
			out = out + "," + brh;
			out = out + "," + budRFrame;
			out = out + "," + budStatus;
			out = out + "," + motherXFrame;
			out = out + "," + motherYFrame;
			out = out + "," + mrx;
			out = out + "," + mry;
			out = out + "," + mrw;
			out = out + "," + mrh;
			out = out + "," + motherRFrame;
			out = out + "," + motherStatusFrame;
			out = out + "\n";

			nRows = nRows + 1;
			File.saveString(out, longCsvPath);
			run("Select None");
		}
		print("Finished propagate for row " + i);
	}

	File.saveString(out, longCsvPath);
	stage = 4;
	showStageBanner();
	showMessage(
		"Stage 3 complete",
		"Events: " + nEvents + "\nFrame rows: " + nRows + "\nSkipped: " + nSkipped +
		"\n\nWrote:\n" + longCsvPath +
		"\n\nStarting Stage 4 — QC / mother-ranker scope."
	);
	runQcStage();
}

// ============================================================
// STAGE 4 — QC / SCOPE (from mark_mother_ranker_scope_from_propagated_long.ijm)
// ============================================================

function runQcStage() {
	if (stage != 4) {
		showMessage("Locked", "QC is locked until Stage 3 is finished.");
		return;
	}
	selectWorkingBrightfield();
	if (!File.exists(longCsvPath)) {
		showMessage("Missing long CSV", longCsvPath);
		return;
	}
	selectWindow(movieTitle);
	run("ROI Manager...");
	roiManager("Reset");

	csv = File.openAsString(longCsvPath);
	csv = replace(csv, "\r\n", "\n");
	csv = replace(csv, "\r", "\n");
	lines = split(csv, "\n");
	if (lines.length < 2) {
		showMessage("Long CSV empty", longCsvPath);
		return;
	}
	header = lines[0];
	headers = split(header, ",");
	sourceRowCol = findColumn(headers, "source_row_index");
	anchorTCol = findColumn(headers, "anchor_t");
	annotatedFrameCol = findColumn(headers, "annotated_frame");
	annotatedSliceCol = findColumn(headers, "annotated_slice");
	statusCol = findColumn(headers, "annotation_status");
	budXCol = findColumn(headers, "bud_x_frame");
	budYCol = findColumn(headers, "bud_y_frame");
	budRoiXCol = findColumn(headers, "bud_roi_x");
	budRoiYCol = findColumn(headers, "bud_roi_y");
	budRoiWCol = findColumn(headers, "bud_roi_w");
	budRoiHCol = findColumn(headers, "bud_roi_h");
	motherXCol = findColumn(headers, "mother_x_frame");
	motherYCol = findColumn(headers, "mother_y_frame");
	motherRoiXCol = findColumn(headers, "mother_roi_x_frame");
	motherRoiYCol = findColumn(headers, "mother_roi_y_frame");
	motherRoiWCol = findColumn(headers, "mother_roi_w_frame");
	motherRoiHCol = findColumn(headers, "mother_roi_h_frame");
	xCol = findColumn(headers, "x");
	yCol = findColumn(headers, "y");
	tCol = findColumn(headers, "t");

	if (statusCol < 0) {
		header = header + ",annotation_status";
		statusCol = headers.length;
		headers = split(header, ",");
	}
	lines[0] = header;
	expectedCols = headers.length;
	for (i = 1; i < lines.length; i++) {
		line = trim(lines[i]);
		if (line == "") continue;
		fields = split(line, ",");
		while (fields.length < expectedCols) fields = appendField(fields, "");
		lines[i] = joinFields(fields);
	}

	anchorKeys = newArray(0);
	for (i = 1; i < lines.length; i++) {
		line = trim(lines[i]);
		if (line == "") continue;
		fields = split(line, ",");
		key = anchorKey(fields, sourceRowCol, anchorTCol, tCol);
		if (key == "") continue;
		if (containsKey(anchorKeys, key) == 0) anchorKeys = appendKey(anchorKeys, key);
	}
	if (anchorKeys.length == 0) {
		showMessage("No anchors", longCsvPath);
		return;
	}

	nMarkedOut = 0;
	nMarkedIn = 0;
	nSkipped = 0;

	for (a = 0; a < anchorKeys.length; a++) {
		key = anchorKeys[a];
		birthIndex = findBirthRowIndex(lines, key, sourceRowCol, anchorTCol, tCol, annotatedFrameCol, annotatedSliceCol);
		if (birthIndex < 0) {
			nSkipped++;
			continue;
		}
		birthFields = split(lines[birthIndex], ",");
		anchorFrame = frameFromFields(birthFields, anchorTCol, tCol, annotatedFrameCol, annotatedSliceCol);
		selectWindow(movieTitle);
		imageJFrame = pipelineFrameToSlice(anchorFrame, zeroBasedFrames);
		if (imageJFrame < 1) imageJFrame = 1;
		if (imageJFrame > nSlices()) imageJFrame = nSlices();
		setSlice(imageJFrame);
		run("Select None");
		roiManager("Reset");
		placeRectRoi(birthFields, budRoiXCol, budRoiYCol, budRoiWCol, budRoiHCol, budXCol, budYCol, 8, "bud");
		placeRectRoi(birthFields, motherRoiXCol, motherRoiYCol, motherRoiWCol, motherRoiHCol, motherXCol, motherYCol, 12, "mother");
		if (xCol >= 0 && yCol >= 0) {
			bx = parseFloat(birthFields[xCol]);
			by = parseFloat(birthFields[yCol]);
			if (!isNaN(bx) && !isNaN(by) && roiManager("count") == 0) {
				makeRectangle(bx - 8, by - 8, 16, 16);
				Roi.setName("bud");
				roiManager("Add");
			}
		}
		currentStatus = fieldValue(birthFields, statusCol, scopeIn);
		msg = "STAGE 4 — QC / mother-ranker scope\n";
		msg = msg + "Anchor " + key + "  (" + (a + 1) + "/" + anchorKeys.length + ")\n";
		msg = msg + "Birth t = " + anchorFrame + "\n";
		msg = msg + "Current status = " + currentStatus + "\n\n";
		msg = msg + "Out-of-scope anchors stay in the CSV but are excluded from Step 8 ranker accuracy.";
		Dialog.create("Mother-ranker scope");
		Dialog.addMessage(msg);
		Dialog.addChoice(
			"Scope",
			newArray("keep in scope", "out of scope for mother ranker", "skip unchanged"),
			defaultChoice(currentStatus, scopeIn, scopeOut)
		);
		Dialog.show();
		choice = Dialog.getChoice();
		newStatus = currentStatus;
		if (choice == "keep in scope") {
			newStatus = scopeIn;
			nMarkedIn++;
		} else if (choice == "out of scope for mother ranker") {
			newStatus = scopeOut;
			nMarkedOut++;
		} else nSkipped++;

		if (choice == "keep in scope" || choice == "out of scope for mother ranker") {
			for (i = 1; i < lines.length; i++) {
				line = trim(lines[i]);
				if (line == "") continue;
				fields = split(line, ",");
				rowKey = anchorKey(fields, sourceRowCol, anchorTCol, tCol);
				if (rowKey == key) {
					fields = setField(fields, statusCol, newStatus);
					lines[i] = joinFields(fields);
				}
			}
			File.saveString(joinLines(lines), longCsvPath);
		}
	}
	File.saveString(joinLines(lines), longCsvPath);
	showMessage(
		"Stage 4 complete — workflow finished",
		"Anchors: " + anchorKeys.length +
		"\nIn scope: " + nMarkedIn +
		"\nOut of scope: " + nMarkedOut +
		"\nSkipped: " + nSkipped +
		"\n\nOutputs in:\n" + outDir +
		"\n  early_manual_buds.csv\n  mother_centroid_annotations.csv\n  bud_mother_rois_propagated_long.csv\n  manual_bud_like_exclusions.csv"
	);
}

// ============================================================
// SHARED HELPERS
// ============================================================

function requireStage(need, actionName) {
	if (stage == need) return true;
	showMessage(
		"Stage locked",
		actionName + " is only available in stage " + need + ".\n" +
		"Current stage: " + stage + ".\n\n" +
		"Finish earlier stages in order (buds → mothers → propagate → QC)."
	);
	return false;
}

// Wait until the user accepts the current frame.
// Primary path: waitForUser (image stays interactive; Enter/OK dismisses the dialog).
// Also arms Locked GT: Accept [enter] so Enter can accept if that shortcut fires.
function waitForAccept(title, msg) {
	acceptPending = false;
	waitingForAccept = true;
	print("---- " + title + " ----");
	print(msg);
	print("Press ENTER or OK to accept.");
	showStatus(title + " — adjust ROIs, then ENTER or OK");
	selectWindow(movieTitle);
	// waitForUser allows drawing on the image while the dialog is open.
	// Enter activates OK when the dialog has focus — the reliable ImageJ path.
	waitForUser(title, msg + "\n\nPress ENTER or OK to accept.");
	waitingForAccept = false;
	acceptPending = false;
	showStatus(title + " — accepted");
}

function showStageBanner() {
	names = newArray("", "1 BUDS", "2 MOTHERS", "3 PROPAGATE", "4 QC");
	showStatus(
		"Locked GT — " + names[stage] +
		" | BF ch " + brightfieldChannel +
		" | " + movieTitle
	);
}

function ensureMovieOpen() {
	if (nImages < 1) {
		moviePath = File.openDialog("Choose movie TIFF");
		if (moviePath == "") exit("No image selected.");
		open(moviePath);
		originalTitle = getTitle();
		if (movieTitle == "") movieTitle = originalTitle;
	} else {
		// Do NOT overwrite movieTitle after BF setup — stages 1–4 must stay
		// on the brightfield working copy, not the multi-channel source.
		if (originalTitle == "") originalTitle = getTitle();
		if (movieTitle == "") movieTitle = getTitle();
		if (bfSetupDone && movieTitle != "" && windowIsOpen(movieTitle)) {
			selectWindow(movieTitle);
		}
	}
	if (moviePath == "") {
		// best-effort path when image already open
		moviePath = getDirectory("image") + getTitle();
	}
	if (outDir == "") outDir = getDirectory("image");
	if (outDir == "") outDir = getDirectory("home");
	initOutputPaths();
}

function selectWorkingBrightfield() {
	// Prefer the BF working copy created in Stage 0.
	if (movieTitle != "" && windowIsOpen(movieTitle)) {
		selectWindow(movieTitle);
		return;
	}
	list = getList("image.titles");
	for (k = 0; k < list.length; k++) {
		if (indexOf(list[k], "_brightfield") >= 0) {
			movieTitle = list[k];
			selectWindow(movieTitle);
			bfSetupDone = true;
			return;
		}
	}
	ensureMovieOpen();
	if (movieTitle != "" && windowIsOpen(movieTitle)) selectWindow(movieTitle);
}

// Jump to a pipeline frame on the working BF stack.
// Uses Stack.setFrame / setPosition when the window is still a hyperstack so
// the visible plane matches the annotated birth frame (setSlice alone is wrong
// on CZT hyperstacks).
function goToMovieFrame(pipelineFrame) {
	selectWindow(movieTitle);
	slice = pipelineFrameToSlice(round(pipelineFrame), zeroBasedFrames);
	if (slice < 1) slice = 1;

	Stack.getDimensions(w, h, c, z, tFrames);
	if (Stack.isHyperstack) {
		if (tFrames > 1) {
			if (slice > tFrames) slice = tFrames;
			Stack.setPosition(1, 1, slice);
			return slice;
		}
		if (z > 1) {
			if (slice > z) slice = z;
			Stack.setPosition(1, slice, 1);
			return slice;
		}
	}
	total = nSlices();
	if (total < 1) total = 1;
	if (slice > total) slice = total;
	setSlice(slice);
	return slice;
}

function currentMovieFrame() {
	selectWindow(movieTitle);
	Stack.getDimensions(w, h, c, z, tFrames);
	if (Stack.isHyperstack && tFrames > 1) {
		Stack.getPosition(ch, sl, fr);
		return fr;
	}
	return getSliceNumber();
}

function movieFrameCount() {
	selectWindow(movieTitle);
	Stack.getDimensions(w, h, c, z, tFrames);
	if (Stack.isHyperstack && tFrames > 1) return tFrames;
	if (Stack.isHyperstack && z > 1 && tFrames <= 1) return z;
	return nSlices();
}

// Collapse leftover singleton C/Z hyperstack dims so annotation is a plain T stack.
function forcePlainTimeStack() {
	selectWindow(movieTitle);
	if (!Stack.isHyperstack) return;
	Stack.getDimensions(w, h, c, z, tFrames);
	if (c <= 1 && z <= 1 && tFrames >= 1) {
		run("Hyperstack to Stack");
		return;
	}
	if (tFrames > 1) {
		run("Reduce Dimensionality...", "frames keep");
	}
	if (Stack.isHyperstack) {
		run("Hyperstack to Stack");
	}
}

function suggestOutDir() {
	if (nImages > 0) {
		d = getDirectory("image");
		if (d != "") return d;
	}
	return getDirectory("home");
}

function initOutputPaths() {
	budsCsvPath = outDir + "early_manual_buds.csv";
	motherCsvPath = outDir + "mother_centroid_annotations.csv";
	longCsvPath = outDir + "bud_mother_rois_propagated_long.csv";
	exclusionsCsvPath = outDir + "manual_bud_like_exclusions.csv";
	// ImageJ: string-returning user functions cannot be used inside concat expressions.
	bfBase = fileBaseName(originalTitle);
	bfCopyPath = outDir + bfBase + "_brightfield.tif";
}

// ------------------------------------------------------------
// STAGE 0 — Brightfield channel setup
// ------------------------------------------------------------

function runBrightfieldSetup() {
	selectWindow(originalTitle);
	// ImageJ: width, height, channels, slices(Z), frames(T)
	Stack.getDimensions(width, height, nCh, nZ, nT);
	isHyper = Stack.isHyperstack || (nCh > 1);

	guessChannels = nCh;
	if (guessChannels < 1) guessChannels = 1;
	layoutDefault = "Hyperstack / composite (C dimension)";
	if (!isHyper && nSlices() > 1) {
		// Likely a flat TC-interleaved page stack
		layoutDefault = "Interleaved pages (T then C, or flat stack)";
		guessChannels = channels;
		if (guessChannels < 1) guessChannels = 3;
	}
	if (nSlices() == 1 && nCh <= 1) {
		layoutDefault = "Already single-channel";
		guessChannels = 1;
	}

	Dialog.create("Stage 0 — Brightfield channel setup");
	Dialog.addMessage(
		"Source movie: " + originalTitle + "\n" +
		"Detected (W×H×C×Z×T): " + width + "×" + height + "×" + nCh + "×" + nZ + "×" + nT + "\n" +
		"Total slices in window: " + nSlices() + "\n\n" +
		"Choose the channel that holds brightfield.\n" +
		"Channel numbering is 1-based (ImageJ). Channel 1 = pipeline index 0.\n" +
		"A single-channel working copy will be created for annotation."
	);
	Dialog.addChoice(
		"Stack layout",
		newArray(
			"Hyperstack / composite (C dimension)",
			"Interleaved pages (TC: frame blocks of C pages)",
			"Already single-channel"
		),
		layoutDefault
	);
	Dialog.addNumber("Number of channels", guessChannels);
	Dialog.addNumber("Brightfield channel (1-based)", brightfieldChannel);
	Dialog.addNumber("Z-plane (1-based, hyperstacks with Z)", 1);
	Dialog.addCheckbox("Save brightfield copy as TIFF in output dir", true);
	Dialog.show();

	layout = Dialog.getChoice();
	channels = round(Dialog.getNumber());
	brightfieldChannel = round(Dialog.getNumber());
	zPlane = round(Dialog.getNumber());
	saveCopy = Dialog.getCheckbox();

	if (channels < 1) {
		showMessage("Invalid channels", "Number of channels must be >= 1.");
		bfSetupDone = false;
		return;
	}
	if (brightfieldChannel < 1 || brightfieldChannel > channels) {
		showMessage(
			"Invalid brightfield channel",
			"Brightfield channel must be between 1 and " + channels + "."
		);
		bfSetupDone = false;
		return;
	}
	if (zPlane < 1) zPlane = 1;

	// ImageJ: assign string function results before concatenating.
	bfBase = fileBaseName(originalTitle);
	bfName = bfBase + "_brightfield";
	// Close a previous working copy with the same name if present.
	if (windowIsOpen(bfName)) {
		selectWindow(bfName);
		close();
	}
	selectWindow(originalTitle);

	if (layout == "Already single-channel") {
		run("Duplicate...", "title=" + bfName + " duplicate");
	} else if (layout == "Hyperstack / composite (C dimension)") {
		extractHyperstackChannel(bfName, brightfieldChannel, zPlane);
	} else {
		extractInterleavedChannel(bfName, channels, brightfieldChannel);
	}

	if (!windowIsOpen(bfName)) {
		showMessage("Setup failed", "Could not create brightfield copy '" + bfName + "'.");
		bfSetupDone = false;
		return;
	}
	selectWindow(bfName);
	movieTitle = bfName;
	forcePlainTimeStack();
	bfCopyPath = outDir + bfName + ".tif";
	if (saveCopy) {
		saveAs("Tiff", bfCopyPath);
		// saveAs may rename window to filename
		movieTitle = getTitle();
		forcePlainTimeStack();
	}
	bfSetupDone = true;
	showStatus(
		"BF setup done: channel " + brightfieldChannel +
		" → " + movieTitle + " (" + movieFrameCount() + " frames)"
	);
}

function extractHyperstackChannel(bfName, channel1based, zPlane1based) {
	selectWindow(originalTitle);
	Stack.getDimensions(width, height, nCh, nZ, nT);
	if (nCh < 1) nCh = 1;
	if (channel1based > nCh) {
		exit("Brightfield channel " + channel1based + " > detected C=" + nCh);
	}
	if (nZ < 1) nZ = 1;
	if (zPlane1based > nZ) zPlane1based = 1;

	// Prefer Duplicate with channel/z filters when hyperstack.
	if (Stack.isHyperstack || nCh > 1 || nZ > 1) {
		args = "title=" + bfName + " duplicate channels=" + channel1based;
		if (nZ > 1) args = args + " slices=" + zPlane1based;
		if (nT > 1) args = args + " frames=1-" + nT;
		run("Duplicate...", args);
		selectWindow(bfName);
		movieTitle = bfName;
		forcePlainTimeStack();
		return;
	}
	// Fallback: duplicate whole stack
	run("Duplicate...", "title=" + bfName + " duplicate");
}

function extractInterleavedChannel(bfName, nChannels, channel1based) {
	selectWindow(originalTitle);
	total = nSlices();
	getDimensions(width, height, junkC, junkS, junkF);
	bitDepth = bitDepth();
	if (total < nChannels) {
		exit("Stack has " + total + " slices but nChannels=" + nChannels);
	}
	nFrames = floor(total / nChannels);
	remainder = total - nFrames * nChannels;
	if (remainder != 0) {
		cont = getBoolean(
			"Incomplete interleaved stack:\n" +
			total + " pages, " + nChannels + " channels → " +
			nFrames + " full frames, remainder " + remainder + ".\n\n" +
			"Extract brightfield channel " + channel1based +
			" for the " + nFrames + " complete frames only?\n" +
			"(Does not assume the missing page is at the end for incomplete channel sets.)"
		);
		if (!cont) {
			bfSetupDone = false;
			exit("Brightfield setup cancelled (incomplete interleaved stack).");
		}
	}
	if (nFrames < 1) exit("No complete frames to extract.");

	type = "8-bit";
	if (bitDepth == 16) type = "16-bit";
	else if (bitDepth == 32) type = "32-bit";
	else if (bitDepth == 24) type = "RGB";

	setBatchMode(true);
	newImage(bfName, type + " black", width, height, nFrames);
	for (t = 0; t < nFrames; t++) {
		srcSlice = t * nChannels + channel1based;
		if (srcSlice > total) {
			setBatchMode(false);
			exit("Missing page " + srcSlice + " for frame " + (t + 1) + " channel " + channel1based);
		}
		selectWindow(originalTitle);
		setSlice(srcSlice);
		run("Select All");
		run("Copy");
		selectWindow(bfName);
		setSlice(t + 1);
		run("Paste");
		run("Select None");
	}
	setBatchMode(false);
	selectWindow(bfName);
}

function fileBaseName(name) {
	// Return filename without final extension. Caller must not embed this
	// call inside a larger string expression (ImageJ macro limitation).
	dot = lastIndexOf(name, ".");
	if (dot > 0) {
		return substring(name, 0, dot);
	}
	return name;
}

function windowIsOpen(title) {
	list = getList("image.titles");
	for (k = 0; k < list.length; k++) {
		if (list[k] == title) {
			return true;
		}
	}
	return false;
}

function findColumn(headers, name) {
	for (j = 0; j < headers.length; j++) {
		h = trim(headers[j]);
		if (h == name) return j;
	}
	return -1;
}

function findBirthRowIndex(lines, key, sourceRowCol, anchorTCol, tCol, annotatedFrameCol, annotatedSliceCol) {
	for (i = 1; i < lines.length; i++) {
		line = trim(lines[i]);
		if (line == "") continue;
		fields = split(line, ",");
		rowKey = anchorKey(fields, sourceRowCol, anchorTCol, tCol);
		if (rowKey == key) {
			anchorFrame = frameFromFields(fields, anchorTCol, tCol, annotatedFrameCol, annotatedSliceCol);
			rowFrame = frameFromFields(fields, -1, -1, annotatedFrameCol, annotatedSliceCol);
			if (rowFrame == anchorFrame) return i;
		}
	}
	for (i = 1; i < lines.length; i++) {
		line = trim(lines[i]);
		if (line == "") continue;
		fields = split(line, ",");
		rowKey = anchorKey(fields, sourceRowCol, anchorTCol, tCol);
		if (rowKey == key) return i;
	}
	return -1;
}

function anchorKey(fields, sourceRowCol, anchorTCol, tCol) {
	if (sourceRowCol >= 0 && fields.length > sourceRowCol) {
		v = trim(fields[sourceRowCol]);
		if (lengthOf(v) > 0) return "row:" + v;
	}
	if (anchorTCol >= 0 && fields.length > anchorTCol) {
		v = trim(fields[anchorTCol]);
		if (lengthOf(v) > 0) return "t:" + v;
	}
	if (tCol >= 0 && fields.length > tCol) {
		v = trim(fields[tCol]);
		if (lengthOf(v) > 0) return "t:" + v;
	}
	return "";
}

function containsKey(keys, key) {
	for (i = 0; i < keys.length; i++) if (keys[i] == key) return true;
	return false;
}

function appendKey(keys, key) {
	out = newArray(keys.length + 1);
	for (i = 0; i < keys.length; i++) out[i] = keys[i];
	out[keys.length] = key;
	return out;
}

function fieldText(fields, col) {
	if (col < 0 || fields.length <= col) return "";
	return trim(fields[col]);
}

function frameFromFields(fields, anchorTCol, tCol, annotatedFrameCol, annotatedSliceCol) {
	if (anchorTCol >= 0 && lengthOf(fieldText(fields, anchorTCol)) > 0)
		return parseInt(fieldText(fields, anchorTCol));
	if (tCol >= 0 && lengthOf(fieldText(fields, tCol)) > 0)
		return parseInt(fieldText(fields, tCol));
	if (annotatedSliceCol >= 0 && lengthOf(fieldText(fields, annotatedSliceCol)) > 0)
		return parseInt(fieldText(fields, annotatedSliceCol));
	if (annotatedFrameCol >= 0 && lengthOf(fieldText(fields, annotatedFrameCol)) > 0)
		return parseInt(fieldText(fields, annotatedFrameCol));
	return -1;
}

function pipelineFrameToSlice(frame, zeroBasedFramesFlag) {
	if (zeroBasedFramesFlag) return frame + 1;
	return frame;
}

function fieldValue(fields, col, defaultValue) {
	if (col < 0 || fields.length <= col) return defaultValue;
	v = trim(fields[col]);
	if (v == "") return defaultValue;
	return v;
}

function setField(fields, col, value) {
	while (fields.length <= col) fields = appendField(fields, "");
	fields[col] = value;
	return fields;
}

function appendField(fields, value) {
	out = newArray(fields.length + 1);
	for (i = 0; i < fields.length; i++) out[i] = fields[i];
	out[fields.length] = value;
	return out;
}

function joinFields(fields) {
	line = fields[0];
	for (i = 1; i < fields.length; i++) line = line + "," + fields[i];
	return line;
}

function joinLines(lines) {
	out = lines[0];
	for (i = 1; i < lines.length; i++) {
		if (lengthOf(trim(lines[i])) > 0) out = out + "\n" + lines[i];
	}
	return out;
}

function defaultChoice(currentStatus, inVal, outVal) {
	if (currentStatus == outVal) return "out of scope for mother ranker";
	if (currentStatus == inVal) return "keep in scope";
	return "skip unchanged";
}

function placeRectRoi(fields, rxCol, ryCol, rwCol, rhCol, cxCol, cyCol, fallbackRadius, roiName) {
	if (rxCol >= 0 && ryCol >= 0 && rwCol >= 0 && rhCol >= 0
		&& fields.length > rhCol && lengthOf(fieldText(fields, rxCol)) > 0 && lengthOf(fieldText(fields, ryCol)) > 0) {
		rx = parseFloat(fields[rxCol]);
		ry = parseFloat(fields[ryCol]);
		rw = parseFloat(fields[rwCol]);
		rh = parseFloat(fields[rhCol]);
		if (rw <= 0) rw = 1;
		if (rh <= 0) rh = 1;
		makeRectangle(rx, ry, rw, rh);
		Roi.setName(roiName);
		roiManager("Add");
		return 1;
	}
	if (cxCol >= 0 && cyCol >= 0 && fields.length > cyCol
		&& lengthOf(fieldText(fields, cxCol)) > 0 && lengthOf(fieldText(fields, cyCol)) > 0) {
		cx = parseFloat(fields[cxCol]);
		cy = parseFloat(fields[cyCol]);
		d = fallbackRadius * 2;
		makeRectangle(cx - fallbackRadius, cy - fallbackRadius, d, d);
		Roi.setName(roiName);
		roiManager("Add");
		return 1;
	}
	return 0;
}
