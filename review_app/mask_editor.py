"""Streamlit controls for manual Joint17 mask corrections."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from imaging import COLORS, CT_CONTEXT_OPTIONS, PALETTE, PLANES, ct_context_trace, mask_mesh, physical_points
from mask_edits import apply_brush, save_draft


PAINT_CANVAS = st.components.v2.component(
    "joint17.mask_paint",
    html='<div class="ct-viewport" role="region" aria-label="CT slice viewport" tabindex="0">'
         '<img alt="CT slice and current mask" draggable="false"></div>',
    css="""
.ct-viewport { container-type: inline-size; max-height: 600px; overflow: auto; }
img {
  display: block;
  width: calc(min(var(--image-width), 100cqw) * var(--zoom));
  max-width: none;
  height: auto;
  margin-inline: auto;
  cursor: crosshair;
  touch-action: none;
}
""",
    js="""
export default function ({data, parentElement, setTriggerValue}) {
  const viewport = parentElement.querySelector(".ct-viewport");
  const image = viewport.querySelector("img");
  const previousZoom = Number(viewport.dataset.zoom || 100);
  const view = viewport.getBoundingClientRect();
  const original = image.getBoundingClientRect();
  const focusX = original.width ? (view.left + viewport.clientWidth / 2 - original.left) / original.width : 0.5;
  const focusY = original.height ? (view.top + viewport.clientHeight / 2 - original.top) / original.height : 0.5;
  viewport.dataset.zoom = String(data.zoom);
  image.style.setProperty("--image-width", data.width + "px");
  image.style.setProperty("--zoom", data.zoom / 100);
  image.src = data.image;

  if (previousZoom !== data.zoom) {
    function restoreFocus() {
      if (Number(viewport.dataset.zoom) !== data.zoom) return;
      const box = image.getBoundingClientRect();
      const frame = viewport.getBoundingClientRect();
      viewport.scrollLeft += box.left + focusX * box.width - frame.left - viewport.clientWidth / 2;
      viewport.scrollTop += box.top + focusY * box.height - frame.top - viewport.clientHeight / 2;
    }
    if (image.complete && image.naturalWidth) restoreFocus();
    else image.addEventListener("load", restoreFocus, {once: true});
  }

  let stroke = null;
  function point(event) {
    const box = image.getBoundingClientRect();
    return [Math.max(0, Math.min(0.99999, (event.clientX - box.left) / box.width)),
            Math.max(0, Math.min(0.99999, (event.clientY - box.top) / box.height))];
  }
  image.onpointerdown = event => {
    if (event.button !== 0) return;
    image.setPointerCapture(event.pointerId);
    stroke = [point(event)];
  };
  image.onpointermove = event => { if (stroke && stroke.length < 159) stroke.push(point(event)); };
  image.onpointerup = event => {
    if (!stroke) return;
    stroke.push(point(event));
    const points = data.positionOnly ? stroke.slice(-1) : stroke;
    stroke = null;
    setTriggerValue("stroke", {slice: data.slice, points});
  };
  image.onpointercancel = () => { stroke = null; };
}
""",
)


def slice_image(volumes, mask, axis, index, label):
    ct = np.take(volumes.ct, index, axis=axis)
    region = np.take(mask, index, axis=axis) == label
    gray = (np.clip((ct.astype(np.float32) + 450) / 2400, 0, 1) * 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    rgb[region] = .4 * rgb[region] + .6 * PALETTE[label]
    if axis != 0:
        rgb = rgb[::-1]
    height, width = np.asarray(gray.shape) * np.delete(volumes.spacing[::-1], axis)
    scale = 570 / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    out = BytesIO()
    Image.fromarray(rgb).resize(size, Image.Resampling.NEAREST).save(out, format="PNG")
    return "data:image/png;base64," + b64encode(out.getvalue()).decode("ascii"), size[0]


def stroke_centres(payload, shape, axis, index):
    """Map browser points to the displayed native slice and fill between samples."""
    if not isinstance(payload, dict) or payload.get("slice") != index:
        raise ValueError("The edited slice changed before the stroke arrived")
    raw = payload.get("points")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 160:
        raise ValueError("Invalid brush stroke")
    try:
        points = np.asarray(raw, dtype=float)
    except (ValueError, TypeError) as error:
        raise ValueError("Invalid brush coordinates") from error
    if points.shape != (len(raw), 2) or not np.isfinite(points).all() or (points < 0).any() or (points >= 1).any():
        raise ValueError("Invalid brush coordinates")
    plane_shape = np.delete(shape, axis)
    points = (points[:, ::-1] * plane_shape).astype(int)
    if axis != 0:
        points[:, 0] = plane_shape[0] - points[:, 0] - 1
    segments = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        steps = int(np.abs(a - b).max())
        if steps:
            segments.append(np.rint(np.linspace(a, b, steps + 1)[1:]).astype(int))
    return np.insert(np.unique(np.concatenate(segments), axis=0), axis, index, axis=1)


def draw_3d(volumes, mask, label, center, radius, key, context=None):
    fig = go.Figure()
    mesh = mask_mesh(volumes, mask == label)
    if mesh is not None:
        points, faces = mesh
        x, y, z = points.T
        i, j, k = faces.T
        fig.add_trace(go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color=COLORS[label], hoverinfo="skip"))
    center = physical_points(volumes, np.asarray(center))
    angle = np.linspace(0, 2 * np.pi, 49)
    for axis in range(3):
        ring = np.insert(np.column_stack((np.cos(angle), np.sin(angle))) * radius, axis, 0, axis=1) + center
        x, y, z = ring.T
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color="#FFB02E", width=5),
                                   hoverinfo="skip", showlegend=False))
    if context is not None:
        fig.add_trace(context)
    fig.update_layout(height=420, showlegend=False, uirevision=key, margin=dict(l=0, r=0, t=0, b=0),
                      scene=dict(aspectmode="data", bgcolor="#17262D", xaxis_visible=False,
                                 yaxis_visible=False, zaxis_visible=False))
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False, "scrollZoom": True})


def edit_case(volumes, paths, stamps, case_id, checkpoint, names, reviewer, output, *, public_case=None):
    prediction_path = paths[2]
    key = f"editor-{public_case or case_id}-{checkpoint[:12]}-{stamps[2]}"
    if public_case:
        st.caption("Open testing. Saved edits are stored as test drafts for the study team.")
    state = st.session_state.get(key)
    if state is None:
        state = {"mask": volumes.prediction.astype(np.uint8, copy=True), "undo": [], "saved": None}
        st.session_state[key] = state
    mask = state["mask"]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        mode = st.segmented_control("Brush", ("2D disk", "3D sphere"), default="2D disk",
                                    required=True, key=f"{key}-mode")
        label = st.selectbox("Edit structure", sorted(names), format_func=names.__getitem__, key=f"{key}-label")
        tool = st.segmented_control("Action", ("Paint", "Erase"), default="Paint",
                                    required=True, key=f"{key}-tool")
        radius = st.slider("Brush radius (mm)", .5, 10., value=1., step=.5, key=f"{key}-radius")
    st.caption("Paint adds the selected label to background. Erase removes only the selected label.")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        if st.button("Undo stroke", disabled=not state["undo"], key=f"{key}-undo"):
            coordinates, before = state["undo"].pop()
            mask[coordinates] = before
            st.rerun()
        if st.button("Save draft", type="primary", disabled=not reviewer, key=f"{key}-save"):
            try:
                state["saved"] = save_draft(output, prediction_path, mask, checkpoint, case_id, reviewer)
            except ValueError as error:
                st.error(str(error))
            except (OSError, RuntimeError):
                st.error("The draft could not be saved. Ask the study team to check the server.")
            else:
                st.success("Draft saved with its review provenance.")
    if not reviewer:
        st.caption("Enter a reviewer ID to save a draft.")
    if state["saved"] is not None and public_case is None:
        latest = state["saved"]
        st.download_button("Download saved mask", (latest / "mask.nii.gz").read_bytes(),
                           file_name=f"joint17-draft-{latest.name}.nii.gz", mime="application/gzip",
                           key=f"{key}-download")

    plane = st.segmented_control("Editing plane", tuple(PLANES), default="Coronal", required=True,
                                 key=f"{key}-plane")
    axis = PLANES[plane]
    center_keys = [f"{key}-center-{dim}" for dim in range(3)]
    if center_keys[0] not in st.session_state:
        points = np.argwhere(mask == label)
        center = np.rint(np.median(points, axis=0)).astype(int) if len(points) else np.asarray(mask.shape) // 2
        for coordinate, value in zip(center_keys, center):
            st.session_state[coordinate] = int(value)
    index = st.slider(f"{plane} slice", 0, mask.shape[axis] - 1,
                      key=center_keys[axis]) if mask.shape[axis] > 1 else 0
    zoom_key = f"{key}-zoom"
    with st.container(horizontal=True, vertical_alignment="bottom"):
        zoom = st.slider("Zoom", 100, 400, step=5, format="%d%%", key=zoom_key, width="stretch")
        st.button("Reset zoom", icon=":material/zoom_out_map:", on_click=st.session_state.__setitem__,
                  args=(zoom_key, 100), disabled=zoom == 100, key=f"{key}-zoom-reset")
    if zoom > 100:
        st.caption("Scroll the zoomed image to pan.")
    position_only = mode == "3D sphere"
    data, width = slice_image(volumes, mask, axis, index, label)
    component = PAINT_CANVAS(data={"image": data, "width": width, "slice": index,
                                   "positionOnly": position_only, "zoom": zoom},
                             key=f"{key}-image-{axis}", on_stroke_change=lambda: None)
    centres = None
    if component.stroke is not None:
        try:
            points = stroke_centres(component.stroke, mask.shape, axis, index)
            if position_only:
                for dim in range(3):
                    if dim != axis:
                        st.session_state[center_keys[dim]] = int(points[0, dim])
            else:
                centres = points
        except ValueError as error:
            st.info(str(error))
    if position_only:
        center = [index if dim == axis else st.session_state[center_keys[dim]] for dim in range(3)]
        background = st.segmented_control("CT context", CT_CONTEXT_OPTIONS,
                                          default="3D CT", required=True, key=f"{key}-ct-context")
        context = ct_context_trace(paths, stamps, background, opacity_key=f"{key}-ct-opacity")
        draw_3d(volumes, mask, label, center, radius, f"{key}-brush-preview", context)
        st.caption("Click the CT slice to position the sphere. Change slices to move it through the volume.")
        if st.button("Apply 3D brush", key=f"{key}-sphere"):
            centres = [center]
    if centres is not None:
        undo = apply_brush(mask, volumes.spacing[::-1], centres, label, radius,
                           axis=None if position_only else axis, erase=tool == "Erase")
        if undo[1].size:
            state["undo"].append(undo)
            st.rerun()
        else:
            st.info("No voxels changed at this position.")
