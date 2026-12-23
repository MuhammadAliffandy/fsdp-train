# Joint17 CT review

A Streamlit viewer for clinician review of the assisted Joint17 test run. The case list reads all 20 patients and their structure scores. Cases with CT and masks on the server can also be reviewed with linked axial, coronal, and sagittal slices or rotatable 3D surfaces.

In **3D view**, **3D CT** starts with a rotatable bone surface from the
entire acquired CT field, including the region around the nose. Adjust
**CT opacity** to see the segmentation through the surface. The CT mesh
uses a reduced-resolution, fixed-density preview for browser performance.
Choose **Off** to see the segmentation by itself. The dedicated
**CT slices** view contains the original 2D comparisons.
Use **Zoom** there to magnify all three aligned panels together.
**Reset zoom** returns to the starting view.

In 3D, **Prediction** includes proposed short FSDP bridges using the 2 mm
geometric rule from the validation audit. Bridges are part of the FSDP
meshes. Use **Reference** to compare and choose **FSDP (RFSDP and LFSDP)**
to focus the scene. The displayed evaluation scores describe the original
saved predictions.

## Start locally

From the repository root, use an environment with the packages in `review_app/requirements.txt`.

```bash
python -m pip install -r review_app/requirements.txt
cd review_app
python -m streamlit run streamlit_app.py
```

Open `http://127.0.0.1:8501`. The viewer uses the standard DGX test output if it exists. If a single imported Joint17 test bundle is available, the viewer can open it locally. Use `JOINT17_DATA_DIR` to choose among multiple exports.

## Run the viewer on DGX

Use the original Joint17 checkpoint to create predictions on DGX with `scripts/evaluate_sam_joint17_cohort.py`. The viewer opens the saved output of that same run. Visiting the website does not start GPU inference.

The current 20-patient run already lives in `outputs/private/joint17_cohort_v1/test` on DGX. Once the `review_app/` folder is copied to the DGX checkout, run the following from the repository root in a Python environment with the viewer dependencies:

```bash
cd ~/raid/Clara/fsdp-train
python -m pip install -r review_app/requirements.txt
bash review_app/run_dgx.sh
```

The launcher checks for complete CT, reference, and prediction exports for all 20 patients and confirms that they use the selected checkpoint from `runs/sam_fsdp_flow_v1/summary.json`. Use `JOINT17_DATA_DIR` and `JOINT17_FLOW_SUMMARY` together if reviewing a different completed run.

For an authorized user connecting from a Mac with DGX access, the following forwards local port 8502 to the DGX viewer. Keep the terminal session open and visit `http://127.0.0.1:8502`. For clinicians who do not have DGX accounts, have the team provide its approved authenticated access to the viewer.

```bash
ssh -N -L 127.0.0.1:8502:127.0.0.1:8501 your-user@your-dgx-host
```

## Share the DGX viewer with ngrok

Use this option with CT data cleared for public release.
Install the ngrok agent on DGX and copy the assigned HTTPS endpoint URL from
the ngrok dashboard. Register the Joint17 authtoken once on DGX:

```bash
cd ~/raid/Clara/fsdp-train
bash review_app/run_ngrok.sh --setup
```

The token is visible while you paste it so you can check it before pressing
Enter. Keep that terminal out of screenshots and screen shares.

The setup creates `${XDG_CONFIG_HOME:-$HOME/.config}/fsdp-train/ngrok.yml`
from the repository's `ngrok-agent.yml` template. The token stays in that
DGX-only file. Both config validation and launch use this file explicitly.
The inspector is disabled so this agent can run alongside other ngrok
projects. The public viewer uses local port `18501` by default. Set
`JOINT17_PORT` to a free port if needed. Use an ngrok endpoint URL assigned
to this project that is available for the tunnel.

In the environment with the viewer dependencies installed, run:

```bash
cd ~/raid/Clara/fsdp-train
JOINT17_NGROK_URL='https://your-assigned-domain.ngrok-free.app' \
bash review_app/run_ngrok.sh
```

Replace the example URL. Anyone with the link can open the website without
signing in. The public viewer uses numbered cases and disables saved reviews.
It still displays the CT images and real 3D predictions. The launcher checks the 20-patient export through
`run_dgx.sh`, waits for the local Streamlit health check, and then starts the
tunnel using `ngrok-policy.yml`. Press Ctrl+C to stop a foreground run.

### Keep the viewer running after SSH disconnects

Stop the current foreground launcher with Ctrl+C before starting in the
background. From the DGX repository root with `fsdp-med3d` active, set
`JOINT17_NGROK_URL` as above and run:

```bash
mkdir -p logs/joint17_viewer
nohup env JOINT17_NGROK_URL="$JOINT17_NGROK_URL" bash review_app/run_ngrok.sh \
  </dev/null >>logs/joint17_viewer/nohup.log 2>&1 &
joint17_viewer_pid=$!
printf '%s\n' "$joint17_viewer_pid" > logs/joint17_viewer/nohup.pid
tail -n 40 -F logs/joint17_viewer/nohup.log
```

Confirm the tunnel is online and the URL loads before disconnecting.
Ctrl+C while following the log stops `tail` only. To stop the background
viewer, check that the saved PID still belongs to this launcher before
sending SIGTERM:

```bash
joint17_viewer_pid=$(cat logs/joint17_viewer/nohup.pid)
ps -p "$joint17_viewer_pid" -o pid,etime,args
# After confirming the displayed command is review_app/run_ngrok.sh:
kill -TERM "$joint17_viewer_pid"
```

This keeps the processes running across SSH disconnects. After a DGX
reboot, start the launcher again.

Before sharing, open the HTTPS link in a private browser window and check that
both the CT slices and the 3D prediction view load without signing in. Keep the
authtoken on DGX. Use the private viewer above when recording clinician reviews.

## Enable images for the entire test set

On DGX the standard directory is `outputs/private/joint17_cohort_v1/test/`. You can use that directory directly when running the app on DGX or package the entire test directory and transfer it through the existing private Drive workflow. For a Mac copy, run on DGX:

```bash
cd ~/raid/Clara/fsdp-train
run=outputs/private/joint17_cohort_v1
archive="$run/Joint17_20_Test_Patients.tar.gz"
tar -czf "$archive" -C "$run" test &&
rclone copyto "$archive" clara_drive:Joint17_20_Test_Patients.tar.gz --progress
```

Download the archive from the same Drive in Chrome, extract it locally, then set `JOINT17_DATA_DIR` to the extracted `test/` folder. The app expects:

```text
test/
  summary.json
  patients.csv
  case_classes.csv
  <original_ct_id>/
    <original_ct_id>_CT.nii.gz
    <original_ct_id>_GT.nii.gz
    <original_ct_id>_Joint17_Prediction.nii.gz
```

To open a different copy, set `JOINT17_DATA_DIR` to the directory containing those files before starting Streamlit:

```bash
JOINT17_DATA_DIR="/absolute/path/to/test" python -m streamlit run streamlit_app.py
```

The app binds to localhost. For access from another machine, use the team's authenticated private access path. A reviewer ID labels review records and does not grant access.

## Correct segmentation masks

From the private viewer, open a case and choose **Edit masks**. It starts
from the saved model mask. Choose a structure and paint or erase using
the **2D disk** brush on a CT slice. **3D sphere** applies a spherical
change across slices. Position it on the CT slice and check the 3D brush
preview before applying it. Use **Zoom** and scroll the slice to inspect
details at larger scales. **Reset zoom** returns to 100%. In the 3D brush
preview, choose **3D CT** to see the bone surface alongside the edited
structure, or **Off** to see the edited structure and brush alone.
**CT opacity** controls visibility through the bone preview. **Undo stroke**
restores the previous change.

Enter a reviewer ID to save a draft or download the latest saved mask.
Each draft has a native-grid NIfTI and provenance JSON under
`outputs/private/joint17_mask_drafts/`, or the directory in
`JOINT17_EDIT_DIR`. The original masks and benchmark scores stay intact.
The public ngrok viewer is read-only by default. For an open editor test
with scans cleared for public release, set `JOINT17_PUBLIC_EDIT=1` when
starting `run_ngrok.sh`. The same link then exposes **Edit masks** and
**Save draft**. Case names stay numbered. Anyone with the link can submit
an unverified draft under `outputs/private/joint17_public_test_drafts/`.
The open test keeps draft downloads and review decisions in the private
workflow. Drafts from the current test cohort must stay outside training
for the current benchmark.

## Appearance

Use the top-right menu to select System, Light, or Dark. System follows your device preference.

## Record decisions

Enter a reviewer ID, choose a case and inspect the matching CT, reference, and prediction. Choose a review target (whole case or a structure), record **Acceptable**, **Needs revision**, or **Unable to assess**, and save. Use **Case list** to export your decisions. Decisions are stored in `outputs/private/joint17_reviews.sqlite3`, keyed by checkpoint, reviewer, patient, and structure. Set `JOINT17_REVIEW_DB` to use a different database path.

The scores describe a GT-assisted benchmark with five GT-derived corrective points per annotated structure. The app displays the doctor’s decision separately from Dice.
