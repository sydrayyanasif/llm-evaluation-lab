"use strict";
const $ = (id) => document.getElementById(id),
  sum = (a) => a.reduce((a, b) => a + b, 0),
  fmt = (x) => x.toFixed(3);
addEventListener(
  "error",
  (e) => ($("error").textContent = e.message || "Unable to load resource"),
);
addEventListener(
  "unhandledrejection",
  (e) => ($("error").textContent = String(e.reason)),
);
function save(name, url) {
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
}
function csv(name, arr) {
  const keys = Object.keys(arr[0]),
    url = URL.createObjectURL(
      new Blob(
        [
          [
            keys.join(","),
            ...arr.map((r) => keys.map((k) => r[k]).join(",")),
          ].join("\n"),
        ],
        { type: "text/csv" },
      ),
    );
  save(name + ".csv", url);
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
const labels = ["Combined", "Length only", "Overlap"],
  keys = ["logistic", "length_only", "overlap"],
  colors = ["#c2a2ff", "#6ce1db", "#ffb268"];
let selected = 0,
  page = 0,
  review = [],
  subset,
  curves;
function metrics(k, t) {
  let tp = 0,
    tn = 0,
    fp = 0,
    fn = 0;
  for (const r of subset)
    if (r[k] >= t) r.label ? tp++ : fp++;
    else r.label ? fn++ : tn++;
  return {
    tp,
    tn,
    fp,
    fn,
    p: tp / (tp + fp || 1),
    r: tp / (tp + fn || 1),
    f: (2 * tp) / (2 * tp + fp + fn || 1),
  };
}
function slice() {
  subset = rows.filter(
    (r) =>
      !+$("length").value ||
      +$("length").value ===
        (r.unique_words < 4 ? 1 : r.unique_words < 10 ? 2 : 3),
  );
  curves = keys.map((k) =>
    Array.from({ length: 101 }, (_, i) => metrics(k, i / 100).f),
  );
  draw();
}
function table() {
  const offset = page * 10;
  $("log").innerHTML =
    review
      .slice(offset, offset + 10)
      .map(
        (r) =>
          "<tr><td>#" +
          r.row +
          "</td><td>" +
          r.label +
          "</td><td>" +
          r.decision +
          "</td><td>" +
          fmt(r.score) +
          "</td><td>" +
          r.tokens +
          "</td></tr>",
      )
      .join("") ||
    '<tr><td colspan="5">No rows match this selection.</td></tr>';
  $("page").textContent = review.length
    ? offset +
      1 +
      "–" +
      Math.min(offset + 10, review.length) +
      " of " +
      review.length
    : "0 rows";
  $("prev").disabled = !page;
  $("next").disabled = offset + 10 >= review.length;
  $("export").disabled = !review.length;
}
$("cards").innerHTML = labels
  .map(
    (s, i) =>
      '<button style="--color:' +
      colors[i] +
      '"><strong>' +
      s +
      "</strong><b></b><small></small></button>",
  )
  .join("");
Array.from($("cards").children).forEach(
  (b, i) =>
    (b.onclick = () => {
      selected = i;
      draw();
    }),
);
function draw() {
  const t = +$("t").value,
    ms = keys.map((k) => metrics(k, t));
  $("cut").value = t.toFixed(2);
  ms.forEach(({ p, r, f }, i) => {
    const b = $("cards").children[i];
    b.setAttribute("aria-pressed", i === selected);
    b.children[1].textContent = fmt(f);
    b.children[2].textContent = "F1 · P " + fmt(p) + " · R " + fmt(r);
  });
  const { tp, tn, fp, fn } = ms[selected];
  $("matrix").innerHTML =
    "<span>Actual ↓</span><span>Flagged</span><span>Passed</span><span>Hallucinated</span>" +
    [tp, fn, fp, tn]
      .map(
        (n, i) =>
          (i === 2 ? "<span>Supported</span>" : "") +
          '<b style="background:' +
          (i === 0 || i === 3
            ? "#194441;color:#84f3d4"
            : "#492943;color:#ffb0ca") +
          '">' +
          n +
          "</b>",
      )
      .join("");
  $("note").textContent =
    labels[selected] +
    " · " +
    (fn + fp) +
    " errors across " +
    subset.length +
    " answers. P = precision, R = recall. Undefined ratios display as zero.";
  let svg = '<svg viewBox="0 0 550 205" font-size="13" fill="#bdb7d2">';
  for (let j = 0; j <= 4; j++) {
    svg +=
      '<path d="M36 ' +
      (172 - j * 40) +
      'H533" stroke="#39364e"/><text x="0" y="' +
      (177 - j * 40) +
      '">' +
      (j / 4).toFixed(2) +
      '</text><text x="' +
      (26 + 123 * j) +
      '" y="197">' +
      (j / 4).toFixed(2) +
      "</text>";
  }
  for (const i of [0, 1, 2].sort(
    (a, b) => (a === selected) - (b === selected),
  )) {
    svg +=
      '<polyline points="' +
      curves[i].map((v, j) => 36 + j * 4.97 + "," + (172 - v * 160)).join(" ") +
      '" fill="none" stroke="' +
      colors[i] +
      '" stroke-width="' +
      (i === selected ? 3.5 : 1.8) +
      '" />';
  }
  $("plot").innerHTML =
    svg +
    '<path d="M' +
    (36 + t * 497) +
    ' 8V175" stroke="white" stroke-dasharray="4 4"/><circle cx="' +
    (36 + t * 497) +
    '" cy="' +
    (172 - ms[selected].f * 160) +
    '" r="5" fill="white"/></svg>';
  $("legend").innerHTML = labels
    .map((s, i) => '<span style="color:' + colors[i] + '">● ' + s + "</span>")
    .join("");
  const key = keys[selected],
    filter = $("type").value;
  review = subset
    .map((r) => ({
      row: r.index,
      question_id: r.question_id,
      context_id: r.context_id,
      label: r.label ? "Hallucinated" : "Supported",
      decision: r[key] >= t ? "Flagged" : "Passed",
      score: r[key],
      tokens: r.unique_words,
    }))
    .filter((r) => {
      let flag = r.decision === "Flagged",
        bad = r.label === "Hallucinated";
      return (
        filter === "all" ||
        (flag !== bad && (filter === "errors" || flag === (filter === "fp")))
      );
    });
  page = 0;
  table();
}
rows.forEach((r, i) => (r.index = i + 1));
$("prev").onclick = () => {
  page--;
  table();
};
$("next").onclick = () => {
  page++;
  table();
};
$("reset").onclick = () => {
  $("t").value = 0.5;
  $("length").value = 0;
  $("type").value = "errors";
  selected = 0;
  slice();
};
$("plot").onclick = (e) => {
  const b = $("plot").firstChild.getBoundingClientRect();
  $("t").value = (((e.clientX - b.left) * 550) / b.width - 36) / 497;
  draw();
};
$("export").onclick = () => csv(keys[selected] + "-" + $("t").value, review);
$("length").onchange = slice;
$("t").oninput = $("type").onchange = draw;
slice();
