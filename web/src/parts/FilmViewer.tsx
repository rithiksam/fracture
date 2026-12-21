import { MULTIPLANAR_TYPE, Niivue, SHOW_RENDER, SLICE_TYPE } from "@niivue/niivue";
import { useEffect, useRef, useState } from "react";
import { type Ladder, specimenUrl } from "../data";

export type View = "planes" | "head";

/** Colors of the error codes written by the engine (see fracture/spatial.py). */
export const CODE_COLORS = {
  correct: "#E9F1F5",
  lost: "#FF6A4D",
  invented: "#4DB8FF",
  before: "#8C9CA8",
} as const;

const channel = (offset: number) =>
  [
    "#000000", CODE_COLORS.correct, CODE_COLORS.lost, CODE_COLORS.invented, CODE_COLORS.before, CODE_COLORS.before,
  ].map((c) => parseInt(c.slice(offset, offset + 2), 16));

interface Props {
  run: string;
  specimen: string;
  ladder: Ladder;
  index: number;
  view: View;
  label: string;
}

/**
 * The whole severity sweep is one 4D volume, so moving the slider is a texture update and not a
 * request.
 */
export default function FilmViewer({ run, specimen, ladder, index, view, label }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const viewer = useRef<Niivue | null>(null);
  const latest = useRef(index);
  const [state, setState] = useState<"loading" | "ready" | string>("loading");
  latest.current = index;

  useEffect(() => {
    let alive = true;
    const nv = new Niivue({
      backColor: [11 / 255, 23 / 255, 34 / 255, 1],
      crosshairWidth: 0,
      show3Dcrosshair: false,
      isOrientCube: false,
      isOrientationTextVisible: true,
      fontSizeScaling: 0.4,
      fontColor: [0.55, 0.65, 0.72, 1],
      loadingText: "",
      dragAndDropEnabled: false,
      multiplanarLayout: MULTIPLANAR_TYPE.GRID,
      multiplanarShowRender: SHOW_RENDER.ALWAYS,
      tileMargin: 8,
      clipPlaneColor: [0, 0, 0, 0],
    });
    setState("loading");
    (async () => {
      await nv.attachToCanvas(canvas.current!);
      // Air is the color of the film and not pure black, so slices have no visible box.
      nv.addColormap("film", { R: [11, 12, 244], G: [23, 24, 248], B: [34, 36, 250], A: ladder.solid ? [0, 1, 9] : [0, 4, 128], I: [0, 1, 255] });
      // In 3D the head is a backdrop, dim enough that a near-white "correct" prediction stands out.
      nv.addColormap("film-dim", { R: [11, 12, 96], G: [23, 24, 112], B: [34, 36, 128], A: [0, 4, 128], I: [0, 1, 255] });
      await nv.loadVolumes([
        { url: specimenUrl(run, specimen, "image.nii.gz"), colormap: "film", cal_min: 0, cal_max: 250 },
        { url: specimenUrl(run, specimen, "codes.nii.gz"), opacity: 0.85, cal_min: 0, cal_max: 5 },
      ]);
      if (!alive) return;
      nv.volumes[1]!.setColormapLabel({
        R: channel(1),
        G: channel(3),
        B: channel(5),
        A: [0, 90, 240, 240, 130, 130],
        I: [0, 1, 2, 3, 4, 5],
        labels: ["", "", "", "", "", ""],
      });
      viewer.current = nv;
      nv.scene.crosshairPos = nv.mm2frac([...ladder.focus] as unknown as Parameters<typeof nv.mm2frac>[0]);
      for (const volume of nv.volumes) nv.setFrame4D(volume.id, latest.current);
      nv.updateGLVolume();
      setState("ready");
    })().catch((error: Error) => alive && setState(error.message));
    return () => {
      alive = false;
      viewer.current = null;
      nv.cleanup?.();
    };
  }, [run, specimen, ladder]);

  useEffect(() => {
    const nv = viewer.current;
    if (!nv || state !== "ready") return;
    for (const volume of nv.volumes) nv.setFrame4D(volume.id, index);
  }, [index, state]);

  useEffect(() => {
    const nv = viewer.current;
    if (!nv || state !== "ready") return;
    if (view === "head") {
      const azimuth = ladder.focus[0] > 0 ? 125 : 235;
      nv.setSliceType(SLICE_TYPE.RENDER);
      nv.setRenderAzimuthElevation(azimuth, 18);
      // A whole head hides what is inside it: cut away the half facing the viewer. The cut
      // applies to the scan only, so the prediction stays whole in front of the cut face.
      if (!ladder.solid) {
        nv.setClipPlane([0, (azimuth + 180) % 360, 18]);
        nv.volumes[0]!.colormap = "film-dim";
      }
    } else {
      nv.setSliceType(SLICE_TYPE.MULTIPLANAR);
      nv.setClipPlane([2, 0, 0]); // no cut
      nv.volumes[0]!.colormap = "film";
    }
    nv.updateGLVolume();
  }, [view, state, ladder]);

  return (
    <div className="film" data-state={state === "ready" ? "ready" : "waiting"}>
      <canvas ref={canvas} role="img" aria-label={label} />
      {state !== "ready" && (
        <p className="film-note">
          {state === "loading" ? "Loading the volume…" : `This browser could not draw the volume. ${state}`}
        </p>
      )}
    </div>
  );
}
