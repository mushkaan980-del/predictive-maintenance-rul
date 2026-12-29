// Turn api/samples/critical.json into critical.csv for testing the upload
const fs = require("fs");
const path = require("path");

const file = path.join(__dirname, "..", "api", "samples", "critical.json");
const sample = JSON.parse(fs.readFileSync(file, "utf8"));
const readings = Object.values(sample).find(Array.isArray);
const columns = Object.keys(readings[0]);

const lines = readings.map((row) => columns.map((c) => row[c]).join(","));
fs.writeFileSync(path.join(__dirname, "critical.csv"), [columns.join(","), ...lines].join("\n"));
console.log(`Wrote critical.csv with ${readings.length} rows`);
