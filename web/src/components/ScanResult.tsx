// One weighing as the operator saw it: the weight with its interval and trust
// status, the depth frames with the animal found in each, and the 3-D model of
// the points the cameras sent. The weighing page shows a scan right after it is
// made; an animal's history shows any earlier scan from what the server kept.
import { useMemo, type ReactNode } from "react";
import { VIEWS, type Preview, type Scan } from "../api/types";
import { fmt, plural, reasonUk, VIEW_UK } from "../lib/text";
import { CloudViewer, cloudFromPreview } from "./CloudViewer";
import { Card, KeyValues, Pill } from "./ui";

export function ScanSummary({ scan, preview, title, aside }: { scan: Scan; preview: Preview | null; title: ReactNode; aside?: ReactNode }) {
  const diff = scan.weight_kg != null && scan.scale_weight_kg != null ? scan.weight_kg - scan.scale_weight_kg : null;
  return (
    <Card title={<>{title} <Pill status={scan.status} /></>} aside={aside}>
      <div className="weight">
        <span className="weight-v">{fmt(scan.weight_kg)}</span><span className="weight-u">кг</span>
      </div>
      <p className="muted">
        {scan.weight_kg == null ? "Масу не видано: проскануйте тварину ще раз."
          : scan.lower_kg == null || scan.upper_kg == null
            ? "Інтервал недоступний: для 90 % інтервалу стадо треба відкалібрувати щонайменше за 9 контрольними тваринами."
            : `90 % інтервал: ${fmt(scan.lower_kg)}–${fmt(scan.upper_kg)} кг (±${fmt((scan.upper_kg - scan.lower_kg) / 2)} кг)`}
      </p>
      {diff != null && (
        <p className="scale-cmp">На вагах <b>{fmt(scan.scale_weight_kg)} кг</b>, різниця {diff >= 0 ? "+" : "−"}{fmt(Math.abs(diff))} кг ({fmt(Math.abs((100 * diff) / scan.scale_weight_kg!), 1)} %)</p>
      )}
      {scan.reasons.length > 0 && <ul className="reasons">{scan.reasons.map((r) => <li key={r}>{reasonUk(r)}</li>)}</ul>}
      {preview?.measures && (
        <KeyValues rows={[
          ["Об’єм тулуба", `${fmt(preview.measures.trunk_volume_m3, 3)} м³`],
          ["Довжина тулуба", `${fmt(preview.measures.trunk_length_m, 2)} м`],
          ["Ширина тулуба", `${fmt(preview.measures.trunk_width_m, 2)} м`],
          ["Висота", `${fmt(preview.measures.height_m, 2)} м`],
        ]} />
      )}
      <p className="small muted">
        {preview?.timing_ms ? `Обробка на сервері ${fmt(preview.timing_ms.total_ms)} мс · ` : ""}модель {scan.model_version} · сканування #{scan.id}
      </p>
    </Card>
  );
}

export function CameraFrames({ preview }: { preview: Preview }) {
  return (
    <Card title="Що побачили камери">
      <div className="thumbs">
        {VIEWS.map((v) => (
          <figure key={v}>
            <img src={preview.views[v].image} alt={`${VIEW_UK[v]}: тварину виділено кольором`} />
            <figcaption>{VIEW_UK[v]} · {fmt(preview.views[v].animal_points)} точок</figcaption>
          </figure>
        ))}
      </div>
    </Card>
  );
}

export function ScanModel({ preview }: { preview: Preview }) {
  const cloud = useMemo(() => cloudFromPreview(preview), [preview]);
  return (
    <Card title="Тривимірна модель">
      <CloudViewer cloud={cloud} />
      <p className="small muted">
        {preview.views_merged ? "Три хмари зведено в одну систему координат за калібруванням станції." : "Для цієї ферми станцію не відкалібровано, тому показано лише верхній ракурс."}
        {` Показано ${fmt(preview.n_points)} ${plural(preview.n_points, "точку", "точки", "точок")} тварини з тих, що надіслали камери під час цього зважування.`}
      </p>
    </Card>
  );
}
