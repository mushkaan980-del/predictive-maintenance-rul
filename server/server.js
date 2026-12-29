// Express backend: upload a CSV of one engine, get a prediction, store it in MongoDB
const express = require("express");
const cors = require("cors");
const multer = require("multer");
const mongoose = require("mongoose");
const { parse } = require("csv-parse/sync");

const PORT = 4000;
const ML_API = "http://127.0.0.1:8000";
const MONGO_URL = "mongodb://127.0.0.1:27017/predictive_maintenance";

const Result = mongoose.model("Result", new mongoose.Schema({
  filename: String,
  status: String,
  rul: Number,
  rul_low: Number,
  rul_high: Number,
  health_score: Number,
  details: Object, // the full API response, including the explanation
}, { timestamps: true }));

const app = express();
app.use(cors());
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 1e6 } });

// CSV text -> list of readings with numbers
function readCsv(buffer) {
  const rows = parse(buffer, { columns: true, skip_empty_lines: true, trim: true, bom: true });
  return rows.map((row) => Object.fromEntries(
    Object.entries(row).map(([key, value]) => [key, value === "" ? null : Number(value)])
  ));
}

// Use a sample from the API as the template for the request body
async function buildBody(readings, engineId) {
  const response = await fetch(`${ML_API}/samples/healthy`);
  const sample = await response.json();
  const listKey = Object.keys(sample).find((key) => Array.isArray(sample[key]));
  return { ...sample, engine_id: engineId, [listKey]: readings.slice(-500) };
}

app.post("/api/upload", upload.single("file"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "Attach a CSV in the 'file' field" });

  let readings;
  try {
    readings = readCsv(req.file.buffer);
  } catch (error) {
    return res.status(400).json({ error: `Could not read the CSV: ${error.message}` });
  }
  if (readings.length === 0) return res.status(400).json({ error: "The CSV has no rows" });

  const response = await fetch(`${ML_API}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(await buildBody(readings, req.file.originalname.replace(/\.csv$/i, ""))),
  });
  const data = await response.json();
  if (!response.ok) return res.status(response.status).json(data);

  const saved = await Result.create({ ...data, filename: req.file.originalname, details: data });
  res.status(201).json(saved);
});

app.get("/api/results", async (req, res) => {
  res.json(await Result.find().sort({ createdAt: -1 }).limit(50));
});

app.use((error, req, res, next) => {
  console.error(error);
  res.status(500).json({ error: error.message });
});

mongoose.connect(MONGO_URL)
  .then(() => app.listen(PORT, () => console.log(`Server running on http://127.0.0.1:${PORT}`)))
  .catch((error) => console.error("MongoDB connection failed:", error.message));
