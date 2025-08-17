-- Enable foreign keys (good practice in SQLite)
PRAGMA foreign_keys = ON;

-- Departments master table
CREATE TABLE IF NOT EXISTS departments (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  name      TEXT NOT NULL UNIQUE,
  priority  INTEGER NOT NULL DEFAULT 999
);

-- Appointment slots
CREATE TABLE IF NOT EXISTS appointments (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  department  INTEGER NOT NULL REFERENCES departments(id) ON DELETE RESTRICT ON UPDATE CASCADE,
  slot_time   TEXT NOT NULL,                -- ISO 8601 string (UTC)
  is_booked   INTEGER NOT NULL DEFAULT 0,   -- 0/1
  booked_by   TEXT,                         -- patient name
  booked_at   TEXT,                         -- ISO timestamp when booked
  notes       TEXT
);

-- Audit log for booking actions (lightweight)
CREATE TABLE IF NOT EXISTS audit_logs (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  event      TEXT NOT NULL,                 -- e.g., BOOKED, CANCELED, etc.
  meta_json  TEXT NOT NULL,                 -- serialized JSON with context
  created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
);

-- Helpful indexes
CREATE INDEX IF NOT EXISTS idx_depts_name         ON departments(name);
CREATE INDEX IF NOT EXISTS idx_appts_dept_time    ON appointments(department, slot_time);
CREATE INDEX IF NOT EXISTS idx_appts_booked       ON appointments(is_booked, slot_time);
CREATE INDEX IF NOT EXISTS idx_appts_booked_by    ON appointments(booked_by);
CREATE INDEX IF NOT EXISTS idx_audit_created_at   ON audit_logs(created_at);
