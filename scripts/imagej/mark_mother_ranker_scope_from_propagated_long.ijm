// mark_mother_ranker_scope_from_propagated_long.ijm
//
// Review bud_mother_rois_propagated_long.csv and mark anchors that are outside
// mother-ranker evaluation scope.
//
// Writes/updates an annotation_status column on the propagated long CSV:
//   mother_anchored              = in scope (default)
//   out_of_scope_mother_ranker   = excluded from Step 8 mother-ranker accuracy
//
// Frame convention: anchor_t / annotated_frame / annotated_slice are 1-based.

macro "Mark mother-ranker scope from propagated long CSV" {

    zeroBasedFrames = false;
    scopeIn = "mother_anchored";
    scopeOut = "out_of_scope_mother_ranker";

    imgPath = File.openDialog("Choose movie TIFF");
    if (imgPath == "") exit("No image selected.");

    csvPath = File.openDialog("Choose bud_mother_rois_propagated_long.csv");
    if (csvPath == "") exit("No CSV selected.");

    outPath = getString("Save updated CSV to:", csvPath);
    if (outPath == "") exit("No output path selected.");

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

    if (sourceRowCol < 0 && anchorTCol < 0 && tCol < 0) {
        exit("CSV needs source_row_index, anchor_t, or t to identify anchors.");
    }
    if (annotatedFrameCol < 0 && annotatedSliceCol < 0) {
        exit("CSV needs annotated_frame or annotated_slice.");
    }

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
        while (fields.length < expectedCols) {
            fields = appendField(fields, "");
        }
        lines[i] = joinFields(fields);
    }

    anchorKeys = newArray(0);
    for (i = 1; i < lines.length; i++) {
        line = trim(lines[i]);
        if (line == "") continue;
        fields = split(line, ",");
        key = anchorKey(fields, sourceRowCol, anchorTCol, tCol);
        if (key == "") continue;
        if (containsKey(anchorKeys, key) == 0) {
            anchorKeys = appendKey(anchorKeys, key);
        }
    }

    if (anchorKeys.length == 0) exit("No anchors found in CSV.");

    nMarkedOut = 0;
    nMarkedIn = 0;
    nSkipped = 0;

    for (a = 0; a < anchorKeys.length; a++) {
        key = anchorKeys[a];
        birthIndex = findBirthRowIndex(lines, key, sourceRowCol, anchorTCol, tCol, annotatedFrameCol, annotatedSliceCol);
        if (birthIndex < 0) {
            print("Skipping anchor " + key + ": birth row not found.");
            nSkipped++;
            continue;
        }

        birthFields = split(lines[birthIndex], ",");
        anchorFrame = frameFromFields(birthFields, anchorTCol, tCol, annotatedFrameCol, annotatedSliceCol);
        imageJFrame = pipelineFrameToSlice(anchorFrame, zeroBasedFrames);

        selectWindow(originalTitle);
        setSlice(imageJFrame);
        run("Select None");
        roiManager("Reset");

        hasBud = placeRectRoi(birthFields, budRoiXCol, budRoiYCol, budRoiWCol, budRoiHCol, budXCol, budYCol, 8, "bud");
        hasMother = placeRectRoi(
            birthFields,
            motherRoiXCol,
            motherRoiYCol,
            motherRoiWCol,
            motherRoiHCol,
            motherXCol,
            motherYCol,
            12,
            "mother"
        );
        if (hasBud == 0 && xCol >= 0 && yCol >= 0) {
            bx = parseFloat(birthFields[xCol]);
            by = parseFloat(birthFields[yCol]);
            makeRectangle(bx - 8, by - 8, 16, 16);
            Roi.setName("bud");
            roiManager("Add");
            hasBud = 1;
        }

        currentStatus = fieldValue(birthFields, statusCol, scopeIn);
        msg = "Anchor key: " + key + "  (" + (a + 1) + "/" + anchorKeys.length + ")\n";
        msg = msg + "Birth frame t = " + anchorFrame + "\n";
        msg = msg + "Current annotation_status = " + currentStatus + "\n\n";
        msg = msg + "Choose scope for mother-ranker evaluation.\n";
        msg = msg + "Out-of-scope anchors remain in the CSV but are excluded from Step 8 ranker accuracy.";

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
        } else {
            nSkipped++;
        }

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
            File.saveString(joinLines(lines), outPath);
        }
    }

    File.saveString(joinLines(lines), outPath);

    doneMsg = "Done.\n";
    doneMsg = doneMsg + "Anchors reviewed: " + anchorKeys.length + "\n";
    doneMsg = doneMsg + "Marked in scope: " + nMarkedIn + "\n";
    doneMsg = doneMsg + "Marked out of scope: " + nMarkedOut + "\n";
    doneMsg = doneMsg + "Skipped unchanged: " + nSkipped + "\n\n";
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
    for (i = 0; i < keys.length; i++) {
        if (keys[i] == key) return true;
    }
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
    if (anchorTCol >= 0 && lengthOf(fieldText(fields, anchorTCol)) > 0) {
        return parseInt(fieldText(fields, anchorTCol));
    }
    if (tCol >= 0 && lengthOf(fieldText(fields, tCol)) > 0) {
        return parseInt(fieldText(fields, tCol));
    }
    if (annotatedSliceCol >= 0 && lengthOf(fieldText(fields, annotatedSliceCol)) > 0) {
        return parseInt(fieldText(fields, annotatedSliceCol));
    }
    if (annotatedFrameCol >= 0 && lengthOf(fieldText(fields, annotatedFrameCol)) > 0) {
        return parseInt(fieldText(fields, annotatedFrameCol));
    }
    return -1;
}

function pipelineFrameToSlice(frame, zeroBasedFrames) {
    if (zeroBasedFrames) return frame + 1;
    return frame;
}

function fieldValue(fields, col, defaultValue) {
    if (col < 0 || fields.length <= col) return defaultValue;
    v = trim(fields[col]);
    if (v == "") return defaultValue;
    return v;
}

function setField(fields, col, value) {
    while (fields.length <= col) {
        fields = appendField(fields, "");
    }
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

function defaultChoice(currentStatus, scopeIn, scopeOut) {
    if (currentStatus == scopeOut) return "out of scope for mother ranker";
    if (currentStatus == scopeIn) return "keep in scope";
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
