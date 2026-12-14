// An animal's history opens any earlier weighing as it was seen: the result,
// the camera frames and the 3-D model of the points uploaded then, or a clear
// note when the server kept no points for it.
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { Preview, Scan } from "../api/types";
import { AppProvider } from "../lib/state";
import { Animal } from "../pages/Animals";

const scan = (id: number, over: Partial<Scan> = {}): Scan => ({
  id, herd_id: 1, animal_tag: "UA-1", created_utc: `2026-12-1${id}T10:00:00Z`, status: "trusted", reasons: [],
  weight_kg: 600 + id, lower_kg: 560, upper_kg: 640, raw_weight_kg: 600, calibration_id: 1, model_version: "x",
  scale_weight_kg: null, weighed_utc: null, ...over,
});
const b64 = (bytes: Uint8Array) => btoa(String.fromCharCode(...bytes));
const PREVIEW: Preview = {
  views: { left: { image: "data:,l", animal_points: 11 }, right: { image: "data:,r", animal_points: 12 }, top: { image: "data:,t", animal_points: 13 } },
  points_mm: b64(new Uint8Array(new Int16Array([0, 0, 1000, 100, 0, 1200, 0, 50, 900]).buffer)),
  point_view: b64(new Uint8Array([0, 1, 2])), view_order: ["left", "right", "top"], n_points: 3, views_merged: true,
  view_agreement: { same_animal: false, footprint_share: 0.3, back_gap_m: 0.3, shift_m: 0.1 },
  trunk_m: [-0.8, 0.8], slices: [], measures: { trunk_volume_m3: 1.234, trunk_length_m: 1.6, trunk_width_m: 0.6, height_m: 1.3 },
};
const SCANS = [
  scan(1, { status: "refused", reasons: ["rescan: the three views contradict each other: a cloud is in the wrong slot or shows another animal"], weight_kg: null, lower_kg: null, upper_kg: null }),
  scan(2),
  scan(3, { status: "refused", reasons: ["rescan: no surface large enough to be an animal"], weight_kg: null, lower_kg: null, upper_kg: null }),
];

beforeEach(() => {
  localStorage.clear();
  Element.prototype.scrollIntoView = vi.fn();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null); // jsdom draws nothing
  vi.spyOn(api, "health").mockResolvedValue({ status: "ok", version: "x" });
  vi.spyOn(api, "demo").mockResolvedValue(null);
  vi.spyOn(api, "herds").mockResolvedValue([{ id: 1, name: "Ферма", created_utc: "2026-12-01T00:00:00Z" }]);
  vi.spyOn(api, "animal").mockResolvedValue(SCANS);
  vi.spyOn(api, "scanPreview").mockImplementation(async (id) => (id === 1 ? PREVIEW : null));
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); });

function history(url = "/animals/UA-1") {
  render(
    <MemoryRouter initialEntries={[url]}>
      <AppProvider><Routes><Route path="/animals/:tag" element={<Animal />} /></Routes></AppProvider>
    </MemoryRouter>,
  );
}
const modelCard = () => screen.getByRole("heading", { name: "Тривимірна модель" }).closest("section")!;

describe("animal history", () => {
  it("opens the 3-D model of the chosen weighing, from that weighing's points", async () => {
    history();
    const buttons = await screen.findAllByRole("button", { name: /^3D-модель зважування/ });
    expect(buttons).toHaveLength(3);
    fireEvent.click(buttons[0]);
    await waitFor(() => expect(within(modelCard()).getByRole("img", { name: "Тривимірна модель тварини" })).toBeTruthy());
    expect(api.scanPreview).toHaveBeenCalledWith(1);
    expect(within(modelCard()).getByText(/Показано 3 точки тварини/)).toBeTruthy();
    expect(screen.getAllByRole("img", { name: /тварину виділено кольором/ })).toHaveLength(3);
    expect(screen.getByText("Масу не видано: проскануйте тварину ще раз.")).toBeTruthy(); // the refused result itself
    expect(buttons[0].getAttribute("aria-pressed")).toBe("true");
  });

  it("says why a weighing has no model", async () => {
    history();
    const buttons = await screen.findAllByRole("button", { name: /^3D-модель зважування/ });
    fireEvent.click(buttons[1]);
    await waitFor(() => expect(within(modelCard()).getByText(/Точки цього зважування не збережено/)).toBeTruthy());
    fireEvent.click(buttons[2]);
    await waitFor(() => expect(within(modelCard()).getByText(/не зміг виділити тварину/)).toBeTruthy());
    expect(screen.queryByText(/Що побачили камери/)).toBeNull();
  });

  it("opens a weighing from the address and closes it again", async () => {
    history("/animals/UA-1?scan=1");
    await waitFor(() => expect(within(modelCard()).getByRole("img", { name: "Тривимірна модель тварини" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Закрити" }));
    expect(screen.queryByRole("heading", { name: "Тривимірна модель" })).toBeNull();
  });
});
