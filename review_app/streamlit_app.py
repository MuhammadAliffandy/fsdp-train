"""Review the Joint17 test set in a browser."""

from html import escape
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from imaging import (COLORS, PLANES, WINDOWS, ct_context_box, ct_density_surface,
                     ct_slice_in_3d, gap_repair_surfaces, load_volumes, select_slice,
                     slice_panels, surfaces)
from review_data import DECISIONS, get_reviews, load_cohort, save_review, volume_paths


st.set_page_config(page_title="CT segmentation review", page_icon=":material/radiology:",
                   layout="wide", initial_sidebar_state="expanded")
APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR.parent
st.html(APP_DIR / "workspace.css")
DEFAULT_DGX = PROJECT / "outputs/private/joint17_cohort_v1/test"
LOCAL_IMPORTS = PROJECT / "outputs/private/imports"
local_exports = [
    directory for directory in sorted(LOCAL_IMPORTS.glob("*_Joint17_CT_GT_Prediction"))
    if (directory / "summary.json").is_file()
]
default_root = (DEFAULT_DGX if DEFAULT_DGX.is_dir() or len(local_exports) != 1
                else local_exports[0])
ROOT = Path(os.getenv("JOINT17_DATA_DIR", str(default_root))).expanduser().resolve()
DB = Path(os.getenv("JOINT17_REVIEW_DB", str(PROJECT / "outputs/private/joint17_reviews.sqlite3")))
PUBLIC_VIEW = os.getenv("JOINT17_PUBLIC_VIEW") == "1"
MEASURES = ("volume_dice", "surface_dice_0_5mm", "surface_dice_1mm")
MEASURE_NAMES = ("Volume overlap", "Boundary match (0.5 mm)", "Boundary match (1 mm)")
GAP_REPAIR = "Gap repair (experimental)"


def percent(value):
    return "—" if pd.isna(value) else f"{value:.1%}"


@st.cache_data(max_entries=100, ttl=1800)
def best_slice(paths, stamps, axis, labels):
    return select_slice(load_volumes(paths, stamps), axis, labels)


def set_slice(key, value):
    st.session_state[key] = value


def open_case(case_name):
    st.session_state["case-id"] = case_name
    st.session_state["review-page"] = "Review case"


def render_legend(labels, names):
    swatches = []
    for label in labels:
        swatches.append(
            f'<span style="display:inline-flex;align-items:center;gap:.35rem;margin:0 .9rem .35rem 0">'
            f'<span aria-hidden="true" style="width:.85rem;height:.85rem;'
            f'border:1px solid #687780;background:{COLORS[label]}"></span>{escape(names[label])}</span>'
        )
    st.html(f'<div aria-label="Structure colors">{"".join(swatches)}</div>')


def render_surfaces(paths, stamps, source, labels, names, case_id, context):
    figure = go.Figure()
    base_source = "Prediction" if source == GAP_REPAIR else source
    for label, points, faces in surfaces(paths, stamps, base_source, labels):
        x, y, z = points.T
        i, j, k = faces.T
        figure.add_trace(go.Mesh3d(
            x=x, y=y, z=z, i=i, j=j, k=k, name=names[label], color=COLORS[label],
            hovertemplate=f"{escape(names[label])}<extra></extra>", showlegend=True,
            lighting=dict(ambient=.55, diffuse=.75, specular=.12),
        ))
    if source == GAP_REPAIR:
        st.caption("Amber shows proposed FSDP bridges. Scores shown above refer to the original prediction.")
        if 1 in labels or 9 in labels:
            repairs = gap_repair_surfaces(paths, stamps)
            count = 0
            for label, (voxels, points, faces) in repairs.items():
                if label not in labels:
                    continue
                count += voxels
                x, y, z = points.T
                i, j, k = faces.T
                name = f"{names[label]} proposed bridge"
                figure.add_trace(go.Mesh3d(
                    x=x, y=y, z=z, i=i, j=j, k=k, name=name, color="#FFB02E",
                    showlegend=True, hovertemplate=f"{escape(name)}<extra></extra>",
                ))
            if not count:
                st.info("No short gaps were filled for the selected FSDP structures.")
        else:
            st.info("Select an FSDP structure to see proposed bridges.")
    if not figure.data:
        st.info("No outline is available for this structure in the selected 3D view.")
        if context is None:
            return
    if context is not None:
        figure.add_trace(context)
    figure.update_layout(
        height=475, margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor="rgba(0,0,0,0)",
        uirevision=f"{case_id}-{labels}",
        scene=dict(aspectmode="data", bgcolor="#17262D",
                   xaxis=dict(title="Left (mm)", visible=False),
                   yaxis=dict(title="Posterior (mm)", visible=False),
                   zaxis=dict(title="Superior (mm)", visible=False),
                   camera=dict(eye=dict(x=.1, y=-2.1, z=.55))),
        legend=dict(title="Structures", font=dict(size=13)),
    )
    st.plotly_chart(figure, width="stretch", key=f"mesh-{case_id}",
                    config={"displaylogo": False, "scrollZoom": True})
    st.caption("Drag to rotate, scroll to zoom, and select a structure in the legend to hide or show it.")


def review_form(reviews, reviewer, checkpoint, case_id, labels, names, focus):
    st.subheader("Your assessment")
    if not reviewer:
        st.info("Enter your initials or reviewer code to save an assessment.")
        return
    options = [0, *labels]
    selected = st.selectbox("What are you reviewing?", options, index=options.index(focus),
                            format_func=lambda label: "Whole case" if label == 0 else names[label],
                            key=f"review-target-{case_id}-{focus}")
    saved = reviews[(reviews["case_id"] == case_id) & (reviews["target"] == selected)]
    current = saved.iloc[0] if not saved.empty else None
    if current is not None:
        st.caption(f"Saved decision: {current['decision']} · {current['reviewed_at']}")
    key = f"{checkpoint[:12]}-{reviewer}-{case_id}-{selected}"
    with st.form(f"review-{key}"):
        decision = st.radio("Is this outline acceptable?", DECISIONS,
                            index=DECISIONS.index(current["decision"]) if current is not None else None,
                            key=f"decision-{key}")
        note = st.text_area("Comments", value=current["note"] if current is not None else "",
                            placeholder="Example: the outline extends beyond the expected boundary.",
                            max_chars=1600, key=f"note-{key}")
        submit = st.form_submit_button("Save decision", icon=":material/save:", type="primary")
    if submit and not decision:
        st.error("Choose a decision before saving.")
    if submit and decision:
        save_review(DB, checkpoint, reviewer, case_id, selected, decision, note)
        st.session_state["review-saved"] = key
        st.rerun()
    if st.session_state.get("review-saved") == key:
        st.success("Decision saved.", icon=":material/check_circle:")


with st.container(horizontal=True, vertical_alignment="center", key="workspace_header"):
    with st.container(width="stretch"):
        st.title("CT segmentation review")
        st.caption("Compare the original scan, the reference outline, and the model’s outline.")
    with st.popover("How to read this", icon=":material/info:"):
        st.write("For this test, the reference annotation guided where Joint17 looked. The model received five correction points per structure.")
        st.write("Volume overlap (Dice) shows how closely the model outline matches the reference. Boundary match shows how much of the surface agrees within the distance shown. Use the images to make your assessment.")
        st.caption("Appearance: open the top-right menu and choose System, Light, or Dark.")
try:
    stamps = tuple((ROOT / filename).stat().st_mtime_ns
                   for filename in ("summary.json", "patients.csv", "case_classes.csv"))
    summary, patients, classes = load_cohort(ROOT, stamps)
except (OSError, ValueError, KeyError) as exc:
    st.error("The review cases could not be loaded.")
    st.caption("Ask your study team to check the case files on the server.")
    print(f"Case files could not be loaded: {exc}", flush=True)
    st.stop()

checkpoint = summary["checkpoint_sha256"]
availability = {case_id: all(path.is_file() for path in volume_paths(ROOT, case_id))
                for case_id in patients["original_ct_id"]}
available_count = sum(availability.values())
case_names = {
    case: f"Case {position:02d}" if PUBLIC_VIEW else case
    for position, case in enumerate(availability, start=1)
}
case_ids = {name: case for case, name in case_names.items()}
first_case = next((case for case, ready in reversed(list(availability.items())) if ready),
                  next(iter(availability)))
with st.sidebar:
    st.header("Patient reviews")
    page = st.segmented_control("Workspace", ("Review case", "Case list"),
                                default="Review case", required=True, key="review-page",
                                label_visibility="collapsed", width="stretch")
    case_name = st.selectbox("Case" if PUBLIC_VIEW else "Patient ID", list(case_ids),
                             index=list(availability).index(first_case), key="case-id",
                             format_func=lambda name: f"{name} · "
                             f"{'images ready' if availability[case_ids[name]] else 'results only'}")
    st.caption(f"Images ready for {available_count} of {len(patients)} cases")
    st.divider()
    if not PUBLIC_VIEW:
        reviewer = st.text_input("Reviewer ID", placeholder="Enter your initials or code",
                                 max_chars=40, key="reviewer").strip()
    st.caption("Choose Light or Dark from the top-right menu.")

if not PUBLIC_VIEW:
    reviews = get_reviews(DB, checkpoint, reviewer)
case_id = case_ids[case_name]
case_column = "Case" if PUBLIC_VIEW else "Patient ID"
if page == "Case list":
    st.header("All patients")
    with st.container(border=True, key="cohort_summary"):
        cols = st.columns(3)
        cols[0].metric("Test cases", len(patients))
        cols[1].metric("FSDP overlap (both sides)", percent(summary["metrics"]["fsdp_bilateral"]["volume_dice"]))
        cols[2].metric("Other structures overlap", percent(summary["metrics"]["non_fsdp"]["volume_dice"]))
    table = pd.DataFrame({
        case_column: patients["original_ct_id"].map(case_names),
        "Structures in prediction": patients["predicted_structures"],
        "Annotated structures": patients["gt_structures"],
        "Volume overlap": patients["all_labels_volume_dice"] * 100,
        "FSDP overlap (both sides)": patients["fsdp_bilateral_volume_dice"] * 100,
        "Images": patients["original_ct_id"].map(lambda case: "Ready" if availability[case] else "Results only"),
    })
    if not PUBLIC_VIEW:
        decisions = reviews[reviews["target"] == 0].set_index("case_id")["decision"].to_dict()
        table["Review"] = patients["original_ct_id"].map(decisions).fillna("Pending")
    percent_columns = {"Volume overlap": st.column_config.NumberColumn(format="%.1f%%"),
                       "FSDP overlap (both sides)": st.column_config.NumberColumn(format="%.1f%%")}
    selection = st.dataframe(table, column_config=percent_columns, height=590,
                             width="stretch", hide_index=True, on_select="rerun",
                             selection_mode="single-row", key="cohort-table")
    if selection.selection.rows:
        chosen = table.iloc[selection.selection.rows[0]][case_column]
        st.button(f"Open {chosen}" if PUBLIC_VIEW else f"Open case {chosen}",
                  on_click=open_case, args=(chosen,),
                  type="primary", icon=":material/arrow_forward:")
    if not PUBLIC_VIEW and reviewer and not reviews.empty:
        names = classes.drop_duplicates("label").set_index("label")["name"].to_dict()
        export = reviews.assign(reviewer=reviewer, checkpoint_sha256=checkpoint,
                                structure=reviews["target"].map({0: "Whole case", **names}))
        st.download_button("Download my reviews", export.to_csv(index=False),
                           file_name="joint17_reviews.csv", mime="text/csv",
                           icon=":material/download:")
    st.stop()

patient = patients.loc[patients["original_ct_id"] == case_id].iloc[0]
rows = classes.loc[classes["original_ct_id"] == case_id].sort_values("label").set_index("label")
names = rows["name"].to_dict()
labels = tuple(int(label) for label in rows.index)
st.header(case_name if PUBLIC_VIEW else f"Patient {case_id}")
with st.container(border=True, key="case_summary"):
    cols = st.columns(3, gap="medium")
    cols[0].metric("Structures predicted", f"{patient['predicted_structures']} / {patient['gt_structures']}",
                   help="Outlines shown in the prediction compared with structures marked in the reference.")
    cols[1].metric("Volume overlap", percent(patient["all_labels_volume_dice"]))
    cols[2].metric("FSDP overlap (both sides)", percent(patient["fsdp_bilateral_volume_dice"]))

metric_data = rows[list(MEASURES)].mul(100).set_axis(MEASURE_NAMES, axis=1)
metric_data.insert(0, "Structure", rows["name"])
metric_data["Prediction"] = rows["predicted_voxels"].map(lambda n: "Present" if n else "Empty")
if not PUBLIC_VIEW:
    metric_data["Review"] = metric_data.index.map(
        reviews.loc[reviews["case_id"] == case_id].set_index("target")["decision"].to_dict()
    ).fillna("Pending")

def structure_table(data):
    st.dataframe(data, width="stretch", hide_index=True, column_config={
        name: st.column_config.NumberColumn(
            format="%.1f%%", help=(
                "How closely the predicted region overlaps the reference (Dice)."
                if name == MEASURE_NAMES[0] else
                "The share of both outlines within the distance shown (Surface Dice)."
            ),
        ) for name in MEASURE_NAMES
    })

if not availability[case_id]:
    st.info("Results are available. Images for this patient have not been loaded on this server.")
    structure_table(metric_data)
    st.stop()

paths = volume_paths(ROOT, case_id)
volume_stamps = tuple(path.stat().st_mtime_ns for path in paths)
try:
    volumes = load_volumes(paths, volume_stamps)
except (OSError, RuntimeError, ValueError) as exc:
    st.error("The images for this patient could not be loaded. Ask your study team to check the case files.")
    print(f"Images could not be loaded for {case_id}: {exc}", flush=True)
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    focus = st.selectbox("Structure", (0, -1, *labels), format_func=lambda label:
                          "All annotated structures" if label == 0 else
                          "FSDP (RFSDP and LFSDP)" if label == -1 else names[label],
                          key=f"focus-{case_name}")
    view = st.segmented_control("View", ("CT slices", "3D view", "Structure results"),
                                default="CT slices", required=True, key="case-view")
shown = (labels if focus == 0 else tuple(label for label in labels if label in (1, 9))
         if focus == -1 else (focus,))
if not shown:
    st.info("No FSDP structure is marked in the reference for this patient.")
else:
    if view == "CT slices":
        with st.container(horizontal=True, vertical_alignment="bottom", key="slice_toolbar"):
            plane = st.segmented_control("Plane", tuple(PLANES), default="Axial", required=True,
                                         key="plane")
            preset = st.selectbox("CT window", tuple(WINDOWS), key="ct-window")
            with st.popover("Overlay settings", icon=":material/tune:"):
                opacity = st.slider("Opacity", min_value=0.15, max_value=1.0, value=0.60, step=0.05)
                crop = st.checkbox("Focus on marked anatomy", value=True)
                outline = st.checkbox("Draw contours only")
        axis = PLANES[plane]
        count = volumes.ct.shape[axis]
        initial = best_slice(paths, volume_stamps, axis, shown)
        slider_key = f"slice-{case_name}-{axis}-{focus}"
        with st.container(horizontal=True, vertical_alignment="center"):
            index = st.slider("Slice", 1, count, value=initial+1, key=slider_key,
                              width="stretch") - 1 if count > 1 else 0
            st.button("Most structures", icon=":material/my_location:",
                      on_click=set_slice, args=(slider_key, initial+1), disabled=count < 2)
        # The widget uses 1-based numbering.
        images, present = slice_panels(volumes, axis, index, shown, WINDOWS[preset], opacity, crop, outline)
        with st.container(border=True, key="image_comparison"):
            st.caption(f"{plane} slice {index+1} of {count} · "
                       f"{len(present)} selected structures visible in the prediction")
            for column, title, image in zip(st.columns(3, gap="small"),
                                           ("Original CT", "Reference", "Model prediction"), images):
                column.markdown(f"**{title}**")
                column.image(image, width="stretch")
            render_legend(shown, names)
    elif view == "3D view":
        with st.container(horizontal=True, vertical_alignment="bottom"):
            source = st.segmented_control("Show in 3D", ("Prediction", GAP_REPAIR, "Reference"),
                                          default="Prediction", required=True)
            background = st.segmented_control("CT context", ("3D CT", "CT slice", "Off"),
                                              default="3D CT", required=True)
        context = None
        if background == "CT slice":
            box = ct_context_box(paths, volume_stamps, shown)
            with st.container(horizontal=True, vertical_alignment="bottom"):
                plane = st.segmented_control("CT plane", tuple(PLANES), default="Axial", required=True,
                                             key="3d-ct-plane")
                axis = PLANES[plane]
                count = volumes.ct.shape[axis]
                initial = best_slice(paths, volume_stamps, axis, shown)
                index = st.slider("CT slice", 1, count, value=initial + 1,
                                  key=f"3d-ct-slice-{case_name}-{axis}-{focus}") - 1 if count > 1 else 0
            points, ct = ct_slice_in_3d(volumes, axis, index, box)
            x, y, z = points.transpose(2, 0, 1)
            context = go.Surface(x=x, y=y, z=z, surfacecolor=ct, cmin=-450, cmax=1950,
                                 colorscale="Gray", opacity=.65, showscale=False, showlegend=True,
                                 name=f"{plane} CT · slice {index + 1}", hoverinfo="skip",
                                 lighting=dict(ambient=1, diffuse=0, specular=0))
        elif background == "3D CT":
            mesh = ct_density_surface(paths, volume_stamps)
            if mesh is None:
                st.info("A 3D bone preview is unavailable for this scan. Choose CT slice to see the original image.")
            else:
                points, faces = mesh
                x, y, z = points.T
                i, j, k = faces.T
                opacity = st.slider("CT opacity", min_value=.10, max_value=.80, value=.25, step=.05)
                context = go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color="#BEC9CD", opacity=opacity,
                                    name="CT bone surface", showlegend=True, hoverinfo="skip")
                st.caption("Bone surface preview from the original scan, within the area captured by CT.")
        render_surfaces(paths, volume_stamps, source, shown, names, case_name, context)
    else:
        structure_table(metric_data.loc[list(shown)])

if not PUBLIC_VIEW:
    st.divider()
    review_form(reviews, reviewer, checkpoint, case_id, labels, names, focus if focus > 0 else 0)
