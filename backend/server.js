// backend/server.js
// Express + SQLite API for Appointments and simple health check.
// Triaging (LLM + fuzzy) is handled by the Python FastAPI on port 5001.

const express = require("express");
const cors = require("cors");
const sqlite3 = require("sqlite3").verbose();
const fs = require("fs");
const path = require("path");

// ---------------- App & Middleware ----------------
const app = express();
app.use(cors());
app.use(express.json());

// ---------------- Database ----------------
const DB_PATH = path.join(__dirname, "database.db");
const db = new sqlite3.Database(DB_PATH);

// Promisified helpers
function run(sql, params = []) {
  return new Promise((resolve, reject) => {
    db.run(sql, params, function (err) {
      if (err) reject(err);
      else resolve(this); // this.lastID, this.changes
    });
  });
}
function get(sql, params = []) {
  return new Promise((resolve, reject) => {
    db.get(sql, params, (err, row) => (err ? reject(err) : resolve(row)));
  });
}
function all(sql, params = []) {
  return new Promise((resolve, reject) => {
    db.all(sql, params, (err, rows) => (err ? reject(err) : resolve(rows)));
  });
}

// Ensure foreign keys
db.serialize(() => {
  db.run("PRAGMA foreign_keys = ON;");
});

// ---------------- Schema bootstrap ----------------
async function ensureSchema() {
  const schemaPath = path.join(__dirname, "schema.sql");
  if (!fs.existsSync(schemaPath)) {
    console.warn("schema.sql not found — skipping");
    return;
  }
  const sql = fs.readFileSync(schemaPath, "utf-8");
  // Split on semicolons that end statements (simple splitter)
  const statements = sql
    .split(/;\s*$/m)
    .map((s) => s.trim())
    .filter(Boolean);

  await run("BEGIN IMMEDIATE;");
  try {
    for (const stmt of statements) {
      await run(stmt + ";");
    }
    await run("COMMIT;");
    console.log("Schema ensured.");
  } catch (e) {
    await run("ROLLBACK;");
    console.error("Schema apply failed:", e.message);
  }
}

// ---------------- Seeding ----------------
async function seedIfEmpty() {
  const cnt = await get("SELECT COUNT(*) AS c FROM departments;");
  if (cnt && cnt.c > 0) return;

  const departments = [
    ["Cardiology", 1],
    ["Neurology", 2],
    ["Pulmonology", 3],
    ["Gastroenterology", 4],
    ["Dermatology", 5],
    ["Family Medicine", 6],
  ];

  await run("BEGIN IMMEDIATE;");
  try {
    for (const [name, priority] of departments) {
      await run("INSERT INTO departments(name, priority) VALUES (?, ?);", [
        name,
        priority,
      ]);
    }

    const now = new Date();
    const addHours = (h) => new Date(now.getTime() + h * 3600 * 1000);
    const deptRows = await all("SELECT id, name FROM departments;");
    const depId = Object.fromEntries(deptRows.map((d) => [d.name, d.id]));

    const slots = [
      ["Cardiology", addHours(12)],
      ["Cardiology", addHours(20)],
      ["Cardiology", addHours(28)],
      ["Neurology", addHours(10)],
      ["Neurology", addHours(30)],
      ["Pulmonology", addHours(8)],
      ["Gastroenterology", addHours(18)],
      ["Dermatology", addHours(26)],
      ["Family Medicine", addHours(6)],
    ];

    for (const [deptName, when] of slots) {
      await run(
        `INSERT INTO appointments(department, slot_time, is_booked)
         VALUES (?, ?, 0);`,
        [depId[deptName], when.toISOString()]
      );
    }

    await run("COMMIT;");
    console.log("Seeded departments and appointments.");
  } catch (e) {
    await run("ROLLBACK;");
    console.error("Seeding failed:", e.message);
  }
}

// ---------------- Routes ----------------

// Health
app.get("/health", (_req, res) => res.json({ ok: true }));

// Next slots
app.get("/appointments/next", async (req, res) => {
  try {
    const { department, limit = 5, horizon_hours = 72 } = req.query;
    if (!department) {
      return res.status(400).json({ error: "department is required" });
    }
    const dep = await get("SELECT id FROM departments WHERE name = ?;", [
      department,
    ]);
    if (!dep) return res.json([]);

    const nowIso = new Date().toISOString();
    const horizon = new Date(
      Date.now() + Number(horizon_hours) * 3600 * 1000
    ).toISOString();

    const rows = await all(
      `SELECT a.id, d.name AS department, a.slot_time
       FROM appointments a
       JOIN departments d ON d.id = a.department
       WHERE a.department = ? AND a.is_booked = 0
         AND a.slot_time BETWEEN ? AND ?
       ORDER BY a.slot_time ASC
       LIMIT ?;`,
      [dep.id, nowIso, horizon, Number(limit)]
    );
    return res.json(rows);
  } catch (e) {
    console.error(e);
    return res.status(500).json({ error: "failed to fetch slots" });
  }
});

// Book slot (transactional)
app.post("/appointments/book", async (req, res) => {
  const { appointment_id, patient_name, patient_age } = req.body || {};
  if (!appointment_id || !patient_name || typeof patient_age === "undefined") {
    return res
      .status(400)
      .json({
        error: "appointment_id, patient_name, patient_age are required",
      });
  }

  try {
    await run("BEGIN IMMEDIATE;");

    const row = await get(
      `SELECT a.id, a.is_booked, a.slot_time, d.name AS department
       FROM appointments a
       JOIN departments d ON d.id = a.department
       WHERE a.id = ?;`,
      [appointment_id]
    );

    if (!row) {
      await run("ROLLBACK;");
      return res.status(404).json({ error: "slot not found" });
    }
    if (row.is_booked) {
      await run("ROLLBACK;");
      return res.status(409).json({ error: "slot already booked" });
    }

    await run(
      `UPDATE appointments
         SET is_booked = 1, booked_by = ?, booked_at = CURRENT_TIMESTAMP
       WHERE id = ?;`,
      [patient_name, appointment_id]
    );

    await run(
      `INSERT INTO audit_logs(event, meta_json)
       VALUES ('BOOKED', json_object(
         'appointment_id', ?, 'patient_name', ?, 'patient_age', ?, 'slot_time', ?, 'department', ?
       ));`,
      [
        appointment_id,
        patient_name,
        Number(patient_age),
        row.slot_time,
        row.department,
      ]
    );

    await run("COMMIT;");

    return res.json({
      confirmation_id: `A-${appointment_id}-${row.slot_time
        .replace(/[-:T]/g, "")
        .slice(0, 12)}`,
      message: "Booking confirmed",
      department: row.department,
      slot_time: row.slot_time,
    });
  } catch (e) {
    console.error(e);
    try {
      await run("ROLLBACK;");
    } catch (_) {}
    return res.status(500).json({ error: "failed to book slot" });
  }
});

// Get bookings by patient
app.get("/appointments/by-patient", async (req, res) => {
  try {
    const name = (req.query.name || "").toString().trim();
    if (!name) return res.status(400).json({ error: "name is required" });

    const rows = await all(
      `SELECT a.id, d.name AS department, a.slot_time, a.booked_by, a.booked_at
       FROM appointments a
       JOIN departments d ON d.id = a.department
       WHERE a.is_booked = 1 AND a.booked_by = ?
       ORDER BY a.slot_time ASC;`,
      [name]
    );
    res.json(rows);
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: "failed to fetch bookings" });
  }
});

// ---------------- Start ----------------
const PORT = process.env.PORT || 4000;
ensureSchema()
  .then(seedIfEmpty)
  .then(() => {
    app.listen(PORT, () =>
      console.log(`API running on http://localhost:${PORT}`)
    );
  })
  .catch((e) => {
    console.error("Startup failed:", e);
    process.exit(1);
  });
