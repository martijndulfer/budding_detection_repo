// annotate_mother_centroids_from_bud_csv.ijm
//
// Reads early_manual_buds.csv-like file:
// Event,Cell,x,y,t
//
// Frame convention: t is 1-based (first movie slice = t 1), matching
// bud_annotation.ijm and budding_detection pipeline regions.csv frame.
//
// For each row, jumps to frame t, overlays the bud anchor,
// waits for user to draw a small ROI around the mother,
// then writes mother centroid annotations to CSV.

macro "Annotate mother centroids from bud CSV" {

    zeroBasedFrames = false;      // t is 1-based (pipeline frame_base=1)
    budRadius = 8;
    defaultMotherRadius = 10;

    imgPath = File.openDialog("Choose movie TIFF");
    if (imgPath == "") exit("No image selected.");

    csvPath = File.openDialog("Choose early_manual_buds.csv");
    if (csvPath == "") exit("No CSV selected.");

    outPath = getString("Output CSV path:", File.getDirectory(csvPath) + "mother_centroid_annotations.csv");
    if (outPath == "") exit("No output selected.");

    open(imgPath);
    originalTitle = getTitle();

    csv = File.openAsString(csvPath);
    csv = replace(csv, "\r\n", "\n");
    csv = replace(csv, "\r", "\n");
    lines = split(csv, "\n");

    if (lines.length < 2) exit("CSV has no data rows.");

    header = lines[0];
    headers = split(header, ",");

    eventCol = findColumn(headers, "Event");
    xCol = findColumn(headers, "x");
    yCol = findColumn(headers, "y");
    tCol = findColumn(headers, "t");

    if (xCol < 0 || yCol < 0 || tCol < 0) {
        exit("CSV must contain at least columns: x, y, t");
    }

    out = header;
    out = out + ",anchor_index";
    out = out + ",mother_x";
    out = out + ",mother_y";
    out = out + ",mother_frame";
    out = out + ",mother_roi_x";
    out = out + ",mother_roi_y";
    out = out + ",mother_roi_w";
    out = out + ",mother_roi_h";
    out = out + ",mother_radius_px";
    out = out + ",mother_status";
    out = out + "\n";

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

        if (eventCol >= 0 && eventName != "Bud") {
            continue;
        }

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

        selectWindow(originalTitle);
        setSlice(imageJFrame);

        run("Remove Overlay");
		makeOval(budX - budRadius, budY - budRadius, 2 * budRadius, 2 * budRadius);
		run("Add Selection...");
		run("Select None");
		setTool("oval");
		
		msg = "Bud anchor row: " + i + "\n";
		msg = msg + "Bud frame t = " + frame + "\n";
		msg = msg + "ImageJ slice = " + imageJFrame + "\n";
		msg = msg + "Bud x = " + d2s(budX, 1) + ", y = " + d2s(budY, 1) + "\n\n";
		msg = msg + "Draw a small ROI around the MOTHER centroid.\n";
		msg = msg + "You can move a few frames with the stack slider if needed.\n";
		msg = msg + "Then press OK.\n";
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
            nAnnotated = nAnnotated + 1;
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
            nSkipped = nSkipped + 1;
        }

        out = out + line;
        out = out + "," + i;
        out = out + "," + motherX;
        out = out + "," + motherY;
        out = out + "," + motherFrame;
        out = out + "," + rx;
        out = out + "," + ry;
        out = out + "," + rw;
        out = out + "," + rh;
        out = out + "," + motherRadius;
        out = out + "," + status;
        out = out + "\n";

        run("Select None");
        File.saveString(out, outPath);

        print("Saved row " + i + " status=" + status);
    }

    File.saveString(out, outPath);

    doneMsg = "Done.\n";
    doneMsg = doneMsg + "Annotated: " + nAnnotated + "\n";
    doneMsg = doneMsg + "Skipped: " + nSkipped + "\n";
    doneMsg = doneMsg + "Saved to:\n" + outPath;

    showMessage("Done", doneMsg);
}


function findColumn(headers, name) {
    for (j = 0; j < headers.length; j++) {
        h = trim(headers[j]);
        if (h == name) return j;
    }
    return -1;
}


// Minimal CSV splitter.
// Good enough for simple CSV files without commas inside quoted fields.
function splitCSVLine(line) {
    return split(line, ",");
}


function isOpen(title) {
    list = getList("image.titles");
    for (k = 0; k < list.length; k++) {
        if (list[k] == title) return true;
    }
    return false;
}