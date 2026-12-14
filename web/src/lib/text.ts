// Ukrainian wording for the operator: numbers, statuses, and the server's
// English reasons and errors turned into what to do next.
import { ApiError } from "../api/client";
import type { Calibration, Scan, ScanStatus, View } from "../api/types";

export const VIEW_UK: Record<View, string> = { left: "Ліва камера", right: "Права камера", top: "Верхня камера" };
export const STATUS_UK: Record<ScanStatus, string> = { trusted: "Довірено", flagged: "Позначено", refused: "Відмова" };

export function fmt(x: number | null | undefined, digits = 0): string {
  if (x == null || Number.isNaN(x)) return "—";
  return Number(x).toLocaleString("uk-UA", { maximumFractionDigits: digits, minimumFractionDigits: digits });
}
/** A weight typed by the operator; a decimal comma is accepted. NaN when it is not a number. */
export const parseKg = (text: string) => parseFloat(text.replace(",", "."));
export const mb = (bytes: number) => `${fmt(bytes / 1048576, 1)} МБ`;
export const when = (iso: string) =>
  new Date(iso).toLocaleString("uk-UA", { dateStyle: "short", timeStyle: "short" });
export const day = (iso: string) => new Date(iso).toLocaleDateString("uk-UA", { day: "2-digit", month: "2-digit" });

/** The interval a herd calibration gives, or why there is none. */
export function intervalText(c: Calibration): string {
  if (c.interval_half_width_kg != null) return `інтервал ±${fmt(c.interval_half_width_kg, 1)} кг`;
  return c.interval_status === "legacy_recalibrate"
    ? "інтервал не збережено старою версією: відкалібруйте ще раз"
    : `інтервалу немає: для 90 % інтервалу потрібно щонайменше 9 контрольних тварин (зараз ${c.n_reference})`;
}

type Rule = [RegExp, string | ((...m: string[]) => string)];
const lower = (v: string) => VIEW_UK[v as View].toLowerCase();
const REASONS: Rule[] = [
  [/^herd not calibrated.*/, "стадо не відкалібровано: зважте 20 тварин на вагах і відкалібруйте"],
  [/^no (\d+) % interval: (\d+) reference weighings, at least (\d+) are needed$/, (_m, lvl, n, need) => `немає ${lvl} % інтервалу: контрольних зважувань ${n}, потрібно щонайменше ${need}`],
  [/^the herd calibration was fitted for another model.*/, "калібрування стада зроблено для іншої версії моделі: відкалібруйте стадо ще раз"],
  [/^calibration saved by an older version without its interval.*/, "калібрування збережене старою версією без інтервалу: відкалібруйте стадо ще раз"],
  [/^the three views do not seem to show the same animal.*/, "три хмари не сходяться за калібруванням станції цієї ферми: схоже, вони від різних тварин або з іншої ферми; перевірте вибрану ферму або проскануйте тварину ще раз"],
  [/^depth noise in (left|right|top) view ([\d.]+) % of range.*$/, (_m, v, x) => `${VIEW_UK[v as View]}: шум глибини ${x.replace(".", ",")} % відстані, більше за допустимі 0,75 %; перевірте камеру`],
  [/^many scattered missing pixels in (left|right|top) view.*$/, (_m, v) => `${VIEW_UK[v as View]}: багато розсіяних пікселів без глибини; протріть скло камери`],
  [/^body volume outside the training range$/, "об’єм тулуба поза діапазоном, на якому навчено модель"],
  [/^too few points in (left|right|top) view$/, (_m, v) => `замало точок у кадрі: ${lower(v)}`],
  [/^rescan: the three views contradict each other.*$/, "хмари суперечать одна одній: файл не в тому слоті або хмари від різних тварин чи з іншої ферми"],
  [/^rescan: (left|right|top): too few depth returns in range$/, (_m, v) => `пересканувати: ${lower(v)} майже нічого не бачить у робочій зоні`],
  [/^rescan: no surface large enough to be an animal$/, "пересканувати: в одному з кадрів не знайдено тварину"],
  [/^rescan: (not enough points to fit a floor|no floor plane within the allowed tilt)$/, "пересканувати: в одному з кадрів не знайдено підлогу; можливо, файл не в тому слоті"],
  [/^rescan: (.*)$/, "пересканувати: $1"],
];

export function reasonUk(reason: string): string {
  for (const [re, uk] of REASONS) {
    const m = reason.match(re);
    if (m) return typeof uk === "string" ? reason.replace(re, uk) : uk(...m);
  }
  return reason;
}

/** Why an earlier weighing has no 3-D model. The server keeps the points of
 * an animal's latest 20 scans (PREVIEWS_PER_ANIMAL in src/cattle3d/api/store.py). */
export function noModelUk(scan: Scan): string {
  if (scan.status === "refused" && !scan.reasons.some((r) => r.includes("contradict"))) {
    return "Моделі немає: сервер не зміг виділити тварину на кадрах цього зважування (причину наведено в результаті), тож будувати її не було з чого.";
  }
  return "Точки цього зважування не збережено. Так буває, якщо його імпортовано без хмар точок (як контрольних тварин демо-ферми), "
    + "зроблено до того, як сервер почав зберігати точки, або якщо тварину відтоді зважили ще 20 разів: сервер зберігає точки лише останніх 20 зважувань.";
}

/** Dataset clouds share one name and size in every view folder, so a file chosen twice is easy to miss. */
export const sameFileUk = (a: View, b: View) =>
  `У слотах «${VIEW_UK[a]}» і «${VIEW_UK[b]}» той самий файл. Для кожного слоту потрібна хмара своєї камери.`;

/** The server found left and right in each other's slots (they line up with the station only swapped). */
export const sidesSwapped = (e: unknown) =>
  e instanceof ApiError && typeof e.detail === "string" && e.detail.startsWith("the left and right clouds are in each other's slots");

const FIELD_UK: Record<string, string> = {
  animal_tag: "номер бирки", scale_weight_kg: "маса на вагах", left: "ліва хмара", right: "права хмара",
  top: "верхня хмара", rig: "калібрування", name: "назва", weight_kg: "маса",
};

export function errorUk(e: unknown): string {
  if (!(e instanceof ApiError)) return e instanceof Error ? e.message : String(e);
  if (e.status === 0) return "Немає зв’язку з сервером.";
  if (e.status === 413) return "Файл завеликий: хмара Kinect v2 важить близько 3,5 МБ, сервер приймає до 16 МБ.";
  const d = e.detail;
  if (Array.isArray(d)) {
    return d.map((x: { loc: string[]; msg: string }) => `Перевірте поле «${FIELD_UK[x.loc[x.loc.length - 1]] ?? x.loc.join(".")}»: ${x.msg}`).join("; ");
  }
  if (typeof d === "string") {
    const cloud = d.match(/^(left|right|top) cloud: (.*)$/);
    if (cloud) return `${VIEW_UK[cloud[1] as View]}: файл не схожий на хмару точок Kinect (${cloud[2]}). Потрібен PLY-кадр 512×424.`;
    const w = d.match(/^scale weight (.*) kg is outside (.*) kg$/);
    if (w) return `Маса на вагах ${w[1]} кг поза межами ${w[2]} кг.`;
    const twin = d.match(/^the (left|right|top) and (left|right|top) clouds are the same file/);
    if (twin) return sameFileUk(twin[1] as View, twin[2] as View);
    const top = d.match(/^the cloud in the top slot was taken by a side camera(?:; the top camera's cloud is in the (left|right) slot)?$/);
    if (top) return `У слоті «${VIEW_UK.top}» хмара бічної камери${top[1] ? `, а хмара верхньої камери, схоже, у слоті «${VIEW_UK[top[1] as View]}»` : ""}. Розкладіть хмари за камерами.`;
    if (sidesSwapped(e)) return "Ліву й праву хмари переплутано місцями: вони сходяться з калібруванням станції лише навпаки.";
    const few = d.match(/^at least (\d+) reference weighings are needed to calibrate a herd, got (\d+)$/);
    if (few) return `Для калібрування потрібно щонайменше ${few[1]} контрольних зважувань, зараз ${few[2]}.`;
    return d;
  }
  return `Помилка сервера ${e.status}`;
}

/** Ukrainian plural: 1 тварина, 2 тварини, 5 тварин. */
export function plural(n: number, one: string, few: string, many: string): string {
  const a = Math.abs(n) % 100, b = a % 10;
  if (a > 10 && a < 20) return many;
  if (b === 1) return one;
  if (b >= 2 && b <= 4) return few;
  return many;
}
