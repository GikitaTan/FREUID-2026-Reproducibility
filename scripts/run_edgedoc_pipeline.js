const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const root = path.resolve(__dirname, "..");
const python = path.join(root, ".venv", "Scripts", "python.exe");
const logDir = path.join(root, "outputs", "edgedoc", "logs");
const statusPath = path.join(logDir, "pipeline_status.json");
const lockPath = path.join(logDir, "pipeline.lock");

fs.mkdirSync(logDir, { recursive: true });

function writeStatus(update) {
  const previous = fs.existsSync(statusPath)
    ? JSON.parse(fs.readFileSync(statusPath, "utf8"))
    : {};
  const next = {
    ...previous,
    ...update,
    updatedAt: new Date().toISOString(),
  };
  fs.writeFileSync(statusPath, JSON.stringify(next, null, 2));
}

function isAlive(pid) {
  if (!pid) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

if (fs.existsSync(lockPath)) {
  const pid = Number(fs.readFileSync(lockPath, "utf8").trim());
  if (isAlive(pid)) {
    console.error(`Pipeline already running with PID ${pid}`);
    process.exit(2);
  }
  fs.unlinkSync(lockPath);
}
fs.writeFileSync(lockPath, String(process.pid));

function runStage(name, args) {
  return new Promise((resolve, reject) => {
    const stdoutPath = path.join(logDir, `${name}.stdout.log`);
    const stderrPath = path.join(logDir, `${name}.stderr.log`);
    const stdout = fs.openSync(stdoutPath, "a");
    const stderr = fs.openSync(stderrPath, "a");
    writeStatus({
      stage: name,
      [`${name}StartedAt`]: new Date().toISOString(),
      [`${name}Stdout`]: stdoutPath,
      [`${name}Stderr`]: stderrPath,
    });
    const child = spawn(python, args, {
      cwd: root,
      stdio: ["ignore", stdout, stderr],
      windowsHide: true,
    });
    writeStatus({ [`${name}Pid`]: child.pid });
    child.on("error", (error) => {
      fs.closeSync(stdout);
      fs.closeSync(stderr);
      reject(error);
    });
    child.on("close", (code, signal) => {
      fs.closeSync(stdout);
      fs.closeSync(stderr);
      writeStatus({
        [`${name}FinishedAt`]: new Date().toISOString(),
        [`${name}ExitCode`]: code,
        [`${name}Signal`]: signal,
      });
      if (code === 0) resolve();
      else reject(new Error(`${name} exited with code ${code}, signal ${signal}`));
    });
  });
}

async function main() {
  writeStatus({
    state: "running",
    root,
    pid: process.pid,
    startedAt: new Date().toISOString(),
  });
  try {
    await runStage("cache", [
      "-u",
      "-m",
      "src.train_edgedoc",
      "cache",
      "--config",
      "configs/edgedoc.yaml",
      "--device",
      "cuda:0",
    ]);
    await runStage("train", [
      "-u",
      "-m",
      "src.train_edgedoc",
      "train",
      "--config",
      "configs/edgedoc.yaml",
      "--device",
      "cuda:0",
    ]);
    await runStage("infer", [
      "-u",
      "-m",
      "src.train_edgedoc",
      "infer",
      "--config",
      "configs/edgedoc.yaml",
      "--device",
      "cuda:0",
    ]);
    writeStatus({ state: "complete", finishedAt: new Date().toISOString() });
  } catch (error) {
    writeStatus({
      state: "failed",
      error: error && error.stack ? error.stack : String(error),
      finishedAt: new Date().toISOString(),
    });
    process.exitCode = 1;
  } finally {
    if (fs.existsSync(lockPath)) fs.unlinkSync(lockPath);
  }
}

main();
