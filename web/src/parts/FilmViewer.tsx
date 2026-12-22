import { MULTIPLANAR_TYPE, Niivue, SHOW_RENDER, SLICE_TYPE } from "@niivue/niivue";
import { useEffect, useRef, useState } from "react";
import { type Ladder, specimenUrl } from "../data";
import { CODE_COLORS } from "./legend";

const channel = (offset: number) =>
  [
    "#000000", CODE_COLORS.correct, CODE_COLORS.lost, CODE_COLORS.invented, CODE_COLORS.before, CODE_COLORS.before,
  ].map((c) => parseInt(c.slice(offset, offset + 2), 16));

interface Props {
  run: string;
  specimen: string;
  ladder: Ladder;
  index: number;
  label: string;
}

/**
 * The whole severity sweep is one 4D volume, so moving the slider is a texture update and not a
 * request.
 */
export default function FilmViewer({ run, specimen, ladder, index, label }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const viewer = useRef<Niivue | null>(null);
  const latest = useRef(index);
  const [state, setState] = useState<"loading" | "ready" | string>("loading");
  latest.current = index;

  useEffect(() => {
    let alive = true;
    const nv = new Niivue({
      backColor: [20 / 255, 22 / 255, 27 / 255, 1],
      crosshairWidth: 0,
      show3Dcrosshair: false,
      isOrientCube: false,
      isOrientationTextVisible: true,
      fontSizeScaling: 0.4,
      fontColor: [0.64, 0.64, 0.67, 1],
      loadingText: "",
      dragAndDropEnabled: false,
      multiplanarLayout: MULTIPLANAR_TYPE.GRID,
      multiplanarShowRender: SHOW_RENDER.NEVER,
      tileMargin: 8,
      clipPlaneColor: [0, 0, 0, 0],
    });
    setState("loading");
    (async () => {
      await nv.attachToCanvas(canvas.current!);
      // Air is the color of the film and not pure black, so slices have no visible box.
      nv.addColormap("film", { R: [20, 21, 220], G: [22, 23, 219], B: [27, 28, 216], A: ladder.solid ? [0, 1, 9] : [0, 4, 128], I: [0, 1, 255] });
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
      nv.setSliceType(SLICE_TYPE.MULTIPLANAR);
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
