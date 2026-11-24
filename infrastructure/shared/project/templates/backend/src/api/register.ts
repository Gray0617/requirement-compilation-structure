import type { Express } from "express";
import type Database from "better-sqlite3";

// API implementation tasks maintain this registry and preserve existing routes.
export function registerApis(app: Express, connection: Database.Database): void {
  // Shared JSON state for applications whose users run in independent browser
  // contexts and must observe each other's data. Harmless for single-context apps.
  connection.exec(
    "CREATE TABLE IF NOT EXISTS app_shared_state (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
  );
  app.get("/api/state/:key", (request, response) => {
    const row = connection
      .prepare("SELECT value FROM app_shared_state WHERE key = ?")
      .get(request.params.key) as { value: string } | undefined;
    response.json({ key: request.params.key, value: row ? JSON.parse(row.value) : null });
  });
  app.put("/api/state/:key", (request, response) => {
    const value = (request.body as { value?: unknown } | undefined)?.value ?? null;
    connection
      .prepare(
        "INSERT INTO app_shared_state (key, value) VALUES (?, ?) " +
          "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
      )
      .run(request.params.key, JSON.stringify(value));
    response.json({ ok: true });
  });
}
