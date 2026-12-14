// Every way the operator can put three clouds into the weighing form, and what
// the form sends. Dataset clouds share one name and size in every view folder
// (`cloud.ply`), so the fakes below do too and only their bytes differ.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "../api/client";
import type { ScanResult, View } from "../api/types";
import { errorUk } from "../lib/text";
import { sameFiles, Weigh } from "../pages/Weigh";

vi.mock("../lib/state", () => ({ useApp: () => ({ herdId: 1, demo: null, changed: () => {} }) }));

const cloud = (view: View) => new File([`cloud-${view}`], "cloud.ply");
const SWAPPED = "the left and right clouds are in each other's slots: they line up with the station calibration only when swapped";
const RESULT: ScanResult = {
  id: 1, herd_id: 1, animal_tag: "UA-1", created_utc: "2026-12-14T10:00:00Z", status: "trusted", reasons: [],
  weight_kg: 600, lower_kg: 560, upper_kg: 640, raw_weight_kg: 600, calibration_id: 1, model_version: "x",
  scale_weight_kg: null, weighed_utc: null, preview: null,
};

let sent: Record<View, string>[] = [];
beforeEach(() => {
  sent = [];
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  vi.spyOn(api, "scan").mockImplementation(async (_herd, form) => {
    const text = async (v: View) => (form.get(v) as File).text();
    sent.push({ left: await text("left"), right: await text("right"), top: await text("top") });
    return RESULT;
  });
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); });

function page() {
  const { container } = render(<MemoryRouter><Weigh /></MemoryRouter>);
  const slots = [...container.querySelectorAll<HTMLButtonElement>(".slot")];
  const slot = (v: View) => slots[["left", "right", "top"].indexOf(v)];
  fireEvent.change(screen.getByPlaceholderText("напр. UA-0427"), { target: { value: "UA-1" } });
  return {
    container,
    slot,
    pick: (v: View, f: File) => fireEvent.change(slot(v).querySelector("input")!, { target: { files: [f] } }),
    drop: (v: View, f: File) => fireEvent.drop(slot(v), { dataTransfer: { files: [f] } }),
    pickMany: (files: File[]) => fireEvent.change(container.querySelector("input[multiple]")!, { target: { files } }),
    weighButton: () => screen.getByRole("button", { name: "Визначити масу" }) as HTMLButtonElement,
  };
}

async function weigh(p: ReturnType<typeof page>) {
  await waitFor(() => expect(p.weighButton().disabled).toBe(false));
  await act(async () => { fireEvent.click(p.weighButton()); });
  return sent[sent.length - 1];
}

const RIGHT = { left: "cloud-left", right: "cloud-right", top: "cloud-top" };

describe("loading the three clouds", () => {
  it("sends each file in its own slot, whichever way it was put there", async () => {
    const ways: [string, (p: ReturnType<typeof page>) => void][] = [
      ["picked one at a time", (p) => (["left", "right", "top"] as View[]).forEach((v) => p.pick(v, cloud(v)))],
      ["picked in another order", (p) => (["top", "right", "left"] as View[]).forEach((v) => p.pick(v, cloud(v)))],
      ["dropped one at a time", (p) => (["right", "top", "left"] as View[]).forEach((v) => p.drop(v, cloud(v)))],
      ["picked and dropped", (p) => { p.drop("left", cloud("left")); p.pick("right", cloud("right")); p.drop("top", cloud("top")); }],
      ["a wrong file replaced", (p) => { p.pick("left", cloud("left")); p.pick("right", cloud("top")); p.pick("top", cloud("top")); p.drop("right", cloud("right")); }],
      ["chosen together, named by view", (p) => p.pickMany(["top", "left", "right"].map((v) => new File([`cloud-${v}`], `cow7_${v}.ply`)))],
    ];
    for (const [, load] of ways) {
      const p = page();
      load(p);
      expect(await weigh(p)).toEqual(RIGHT);
      cleanup();
    }
  });

  it("will not send the same file in two slots", async () => {
    const p = page();
    p.pick("left", cloud("left"));
    p.pick("right", cloud("left")); // the picker reopened in the left folder
    p.pick("top", cloud("top"));
    expect(await screen.findByText(/У слотах «Ліва камера» і «Права камера» той самий файл/)).toBeTruthy();
    expect(p.weighButton().disabled).toBe(true);
    expect(p.slot("left").className).toContain("twin");
    p.pick("right", cloud("right"));
    expect(await weigh(p)).toEqual(RIGHT);
    expect(p.container.querySelector(".twin")).toBeNull();
  });

  it("offers to swap left and right when the server finds them swapped", async () => {
    vi.mocked(api.scan).mockRejectedValueOnce(new ApiError(422, SWAPPED));
    const p = page();
    p.pick("left", cloud("right"));
    p.pick("right", cloud("left"));
    p.pick("top", cloud("top"));
    await weigh(p);
    fireEvent.click(await screen.findByRole("button", { name: "Поміняти ліву й праву хмари місцями" }));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(await weigh(p)).toEqual(RIGHT);
    expect(screen.queryByRole("button", { name: "Поміняти ліву й праву хмари місцями" })).toBeNull();
  });
});

describe("slot mix-ups", () => {
  it("finds files with the same bytes whatever their names", async () => {
    const same = await sameFiles({ left: { blob: cloud("left"), label: "a" }, top: { blob: new File(["cloud-left"], "b.ply"), label: "b" } });
    expect(same).toEqual([["left", "top"]]);
    expect(await sameFiles({ left: { blob: cloud("left"), label: "a" }, right: { blob: cloud("right"), label: "a" } })).toEqual([]);
  });

  it("says which slots are wrong", () => {
    expect(errorUk(new ApiError(422, "the left and top clouds are the same file: each slot needs the cloud of its own camera")))
      .toBe("У слотах «Ліва камера» і «Верхня камера» той самий файл. Для кожного слоту потрібна хмара своєї камери.");
    expect(errorUk(new ApiError(422, "the cloud in the top slot was taken by a side camera; the top camera's cloud is in the right slot")))
      .toBe("У слоті «Верхня камера» хмара бічної камери, а хмара верхньої камери, схоже, у слоті «Права камера». Розкладіть хмари за камерами.");
    expect(errorUk(new ApiError(422, SWAPPED))).toContain("переплутано місцями");
  });
});
