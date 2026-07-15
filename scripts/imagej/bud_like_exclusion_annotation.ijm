// bud_like_exclusion_annotation.ijm
//
// Click bud-like objects that look like buds but are NOT true budding events.
// Uses the same 1-based frame convention as bud_annotation.ijm (t = stack slice).
//
// Category not_a_bud: forgive matching pipeline detections in Step 8 bud precision (FP).
//
// For mother-ranker out-of-scope review, use
// mark_mother_ranker_scope_from_propagated_long.ijm on bud_mother_rois_propagated_long.csv.
//
// Export to eval_<movie>/validation/manual_bud_like_exclusions.csv

var nextId = 1;
var channels = 3;

macro "Bud-like Exclusion Tool -C44f-o4499" {
	getCursorLoc(x, y, t, flags);
	addExclusion("NotABud", "not_a_bud", x, y, t + 1);
}

macro "Not a bud (precision exclusion) [n]" {
	getCursorLoc(x, y, t, flags);
	addExclusion("NotABud", "not_a_bud", x, y, t + 1);
}

macro "Undo last exclusion [u]" {
	if (nResults <= 0) {
		showStatus("No rows to undo.");
		exit();
	}
	row = nResults - 1;
	removedId = getResult(" ", row);
	if (!isNaN(removedId) && removedId >= nextId - 1) {
		nextId = removedId;
	}
	Table.deleteRow(row);
	updateResults;
	showStatus("Removed exclusion row " + (row + 1));
}

macro "Settings [s]" {
	Dialog.create("Bud-like exclusion annotator");
	Dialog.addNumber("Number of channels", channels);
	Dialog.addNumber("Next exclusion id", nextId);
	Dialog.show();

	channels = Dialog.getNumber();
	nextId = Dialog.getNumber();
	showStatus("Next exclusion id: " + nextId);
}

macro "Write CSV [w]" {
	if (nResults <= 0) exit("Results table is empty. Click exclusions first.");

	defaultPath = getDirectory("home") + "manual_bud_like_exclusions.csv";
	if (isOpen("Results")) {
		defaultPath = getDirectory("image") + "manual_bud_like_exclusions.csv";
	}
	outPath = getString("Save exclusions CSV:", defaultPath);
	if (outPath == "") exit("No output path selected.");

	f = File.open(outPath);
	if (f == "") exit("Could not open output file: " + outPath);

	print(f, " ,Event,Category,x,y,t");
	for (row = 0; row < nResults; row++) {
		id = getResult(" ", row);
		event = getResultString("Event", row);
		category = getResultString("Category", row);
		x = getResult("x", row);
		y = getResult("y", row);
		t = getResult("t", row);
		print(f, id + "," + event + "," + category + "," + x + "," + y + "," + t);
	}
	File.close(f);
	showStatus("Wrote " + nResults + " rows to " + outPath);
}

macro "Help [h]" {
	helpText = "Bud-like exclusion annotator\n\n"
		+ "Click bud-like objects that are NOT true buds.\n"
		+ "These are forgiven as false positives in Step 8 bud precision.\n\n"
		+ "Shortcuts:\n"
		+ "  n  Not a bud (precision exclusion)\n"
		+ "  u  Undo last row\n"
		+ "  s  Settings (channels, next id)\n"
		+ "  w  Write manual_bud_like_exclusions.csv\n"
		+ "  h  This help\n\n"
		+ "Mother-ranker out-of-scope review uses a separate macro:\n"
		+ "  mark_mother_ranker_scope_from_propagated_long.ijm\n\n"
		+ "Frame t is 1-based (first movie slice = t 1), matching bud_annotation.ijm.\n\n"
		+ "Save under eval_<movie>/validation/manual_bud_like_exclusions.csv";
	showMessage(helpText);
}

function addExclusion(event, category, x, y, t) {
	row = nResults;
	setResult(" ", row, nextId);
	setResult("Event", row, event);
	setResult("Category", row, category);
	setResult("x", row, x);
	setResult("y", row, y);
	setResult("t", row, t);

	nextId += 1;

	Table.sort("t");
	updateResults;
	showStatus(category + " @" + x + "," + y + " t=" + t);
}
