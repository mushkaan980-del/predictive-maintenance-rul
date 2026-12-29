// Turn each sample JSON into a CSV for testing uploads
const fs = require("fs");
const path = require("path");

for (const name of ["critical", "warning", "healthy"]) {
  const file = path.join(__dirname, "..", "api", "samples", `${name}.json`);
  const sample = JSON.parse(fs.readFileSync(file, "utf8"));
  const readings = Object.values(sample).find(Array.isArray);
  const columns = Object.keys(readings[0]);
  const lines = readings.map((row) => columns.map((c) => row[c]).join(","));
  fs.writeFileSync(path.join(__dirname, `${name}.csv`), [columns.join(","), ...lines].join("\n"));
  console.log(`Wrote ${name}.csv`);
}
