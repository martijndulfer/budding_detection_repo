// annotate_mother_centroids_multiframe_from_bud_csv.ijm
//
// Reads early_manual_buds.csv-like file:
// Event,Cell,x,y,t
//
// For each Bud row, steps through frames around t.
// On each frame, draw a small ROI around the mother if visible.
// Press OK to record it.
// Leave no ROI and press OK to skip that frame.
//
// Output is LONG FORMAT:
// one row per mother ROI point.
//
// Frame convention: t, annotated_frame, and annotated_slice are all 1-based
// (first movie slice = 1), matching bud_annotation.ijm and pipeline frame.

macro "Annotate mother centroids multi-frame from bud CSV" {

    // ---------------- USER SETTINGS ----------------

    zeroBasedFrames = false;      // t is 1-based (pipeline frame_base=1)
    frameBefore = 3;              // annotate from t - frameBefore
    frameAfter = 5;               // annotate until t + frameAfter
    budRadius = 8;                // displayed red bud anchor radius
    defaultMotherRadius = 10;     // fallback if ROI is tiny/point-like

    // ------------------------------------------------

    imgPath = File.openDialog("Choose movie TIFF");
    if (imgPath == "") exit("No image selected.");

    csvPath = File.openDialog("Choose early_manual_buds.csv");
    if (csvPath == "") exit("No CSV selected.");

    outPath = getString("Output CSV path:", File.getDirectory(csvPath) + "mother_centroid_points_long.csv");
    if (outPath == "") exit("No output selected.");

    open(imgPath);
    originalTitle = getTitle();
    totalSlices = nSlices();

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
    out = out + ",point_index";
    out = out + ",anchor_t";
    out = out + ",annotated_frame";
    out = out + ",annotated_slice";
    out = out + ",mother_x";
    out = out + ",mother_y";
    out = out + ",mother_roi_x";
    out = out + ",mother_roi_y";
    out = out + ",mother_roi_w";
    out = out + ",mother_roi_h";
    out = out + ",mother_radius_px";
    out = out + ",mother_point_status";
    out = out + "\n";

    nPoints = 0;
    nSkippedFrames = 0;
    nEvents = 0;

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

        nEvents = nEvents + 1;
        anchorFrame = round(t);
        pointIndexForEvent = 0;

        startFrame = anchorFrame - frameBefore;
        endFrame = anchorFrame + frameAfter;

        for (f = startFrame; f <= endFrame; f++) {

            imageJFrame = f;
            if (zeroBasedFrames) imageJFrame = f + 1;

            if (imageJFrame < 1 || imageJFrame > totalSlices) {
                continue;
            }

            selectWindow(originalTitle);
            setSlice(imageJFrame);

            run("Remove Overlay");
            makeOval(budX - budRadius, budY - budRadius, 2 * budRadius, 2 * budRadius);
            run("Add Selection...");
            run("Select None");
            setTool("oval");

            msg = "Bud anchor row: " + i + "\n";
            msg = msg + "Anchor t = " + anchorFrame + "\n";
            msg = msg + "Current frame = " + f + "\n";
            msg = msg + "ImageJ slice = " + imageJFrame + "\n";
            msg = msg + "Bud x = " + d2s(budX, 1) + ", y = " + d2s(budY, 1) + "\n\n";
            msg = msg + "Draw a small ROI around the MOTHER if visible in this frame.\n";
            msg = msg + "Then press OK.\n\n";
            msg = msg + "Leave no ROI and press OK to skip this frame.";

            waitForUser("Mother ROI point", msg);

            hasRoi = selectionType() != -1;

            if (hasRoi) {
                getSelectionBounds(rx, ry, rw, rh);

                if (rw <= 0) rw = 1;
                if (rh <= 0) rh = 1;

                motherX = rx + rw / 2;
                motherY = ry + rh / 2;
                motherRadius = maxOf(defaultMotherRadius, 0.5 * maxOf(rw, rh));

                pointIndexForEvent = pointIndexForEvent + 1;
                nPoints = nPoints + 1;

                out = out + line;
                out = out + "," + i;
                out = out + "," + pointIndexForEvent;
                out = out + "," + anchorFrame;
                out = out + "," + f;
                out = out + "," + imageJFrame;
                out = out + "," + motherX;
                out = out + "," + motherY;
                out = out + "," + rx;
                out = out + "," + ry;
                out = out + "," + rw;
                out = out + "," + rh;
                out = out + "," + motherRadius;
                out = out + ",mother_point";
                out = out + "\n";

                print("Saved mother point: anchor row " + i + ", frame " + f);
            } else {
                nSkippedFrames = nSkippedFrames + 1;
                print("Skipped frame: anchor row " + i + ", frame " + f);
            }

            run("Select None");
            File.saveString(out, outPath);
        }
    }

    File.saveString(out, outPath);

    doneMsg = "Done.\n";
    doneMsg = doneMsg + "Bud events visited: " + nEvents + "\n";
    doneMsg = doneMsg + "Mother ROI points saved: " + nPoints + "\n";
    doneMsg = doneMsg + "Skipped frames: " + nSkippedFrames + "\n\n";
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
