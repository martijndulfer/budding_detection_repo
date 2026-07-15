// propagate_existing_bud_mother_rois.ijm
//
// Reads mother_centroid_annotations.csv-like file.
// This file already contains:
//   x,y,t                         = bud anchor
//   mother_roi_x/y/w/h            = initial mother ROI
//   mother_x,mother_y             = fallback mother centroid
//   mother_radius_px              = fallback mother radius
//
// For each anchored event:
//   - automatically places the mother ROI from the CSV
//   - automatically places the bud ROI at the bud anchor for frames >= t
//   - steps through t-frameBefore ... t+frameAfter
//   - you adjust only if needed
//   - saves one long-format row per frame
//
// Frame convention: t, anchor_t, annotated_frame, and annotated_slice are all
// 1-based (first movie slice = 1), matching bud_annotation.ijm and pipeline frame.

macro "Propagate existing bud and mother ROIs" {

    // ---------------- USER SETTINGS ----------------

    zeroBasedFrames = false;      // t is 1-based (pipeline frame_base=1)
    frameBefore = 3;
    frameAfter = 5;

    defaultBudRadius = 8;
    defaultMotherRadius = 12;

    // Only rows with this status are used. Set to "" to use all rows.
    requiredMotherStatus = "mother_anchored";

    // ------------------------------------------------

    imgPath = File.openDialog("Choose movie TIFF");
    if (imgPath == "") exit("No image selected.");

    csvPath = File.openDialog("Choose mother_centroid_annotations.csv");
    if (csvPath == "") exit("No CSV selected.");

    outDefault = File.getDirectory(csvPath) + "bud_mother_rois_propagated_long.csv";
    outPath = getString("Output CSV path:", outDefault);
    if (outPath == "") exit("No output selected.");

    open(imgPath);
    originalTitle = getTitle();
    totalSlices = nSlices();

    run("ROI Manager...");
    roiManager("Reset");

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

    motherXCol = findColumn(headers, "mother_x");
    motherYCol = findColumn(headers, "mother_y");
    motherFrameCol = findColumn(headers, "mother_frame");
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

        // Initial mother ROI from stored ROI if available.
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
        lastBudR = defaultBudRadius;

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
            roiManager("Reset");

            hasBudRoi = 0;

            // Bud ROI is only saved from birth onward.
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

            msg = "Source row " + i + "\n";
            msg = msg + "Birth frame t = " + anchorFrame + "\n";
            msg = msg + "Current frame = " + f + "\n";
            msg = msg + "ImageJ slice = " + imageJFrame + "\n\n";
            msg = msg + "ROIs are preloaded from your existing annotation.\n";
            msg = msg + "Adjust only if needed.\n\n";
            msg = msg + "ROI Manager entries:\n";
            if (hasBudRoi == 1) msg = msg + "  0 = bud\n";
            msg = msg + "  " + motherIndex + " = mother\n\n";
            msg = msg + "Press OK to save this frame.";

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
            File.saveString(out, outPath);
            run("Select None");
        }

        print("Finished row " + i);
    }

    File.saveString(out, outPath);

    doneMsg = "Done.\n";
    doneMsg = doneMsg + "Events visited: " + nEvents + "\n";
    doneMsg = doneMsg + "Skipped rows: " + nSkipped + "\n";
    doneMsg = doneMsg + "Frame rows saved: " + nRows + "\n\n";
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
