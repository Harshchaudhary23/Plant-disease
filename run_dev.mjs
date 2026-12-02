import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = path.dirname(fileURLToPath(import.meta.url));
const backendDir = path.join(rootDir, 'backend');
const frontendDir = path.join(rootDir, 'frontend');
const isWin = process.platform === 'win32';

const venvPython = isWin
  ? path.join(backendDir, '.venv', 'Scripts', 'python.exe')
  : path.join(backendDir, '.venv', 'bin', 'python');
const pythonCmd = fs.existsSync(venvPython) ? venvPython : 'python';

const children = [];
let shuttingDown = false;

/**
 * Prefix each output line from a child stream with a colored service tag.
 */
function pipeWithPrefix(stream, label, colorCode, target) {
  let buffer = '';
  stream.on('data', (chunk) => {
    buffer += chunk.toString();
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      target.write(`\x1b[${colorCode}m[${label}]\x1b[0m ${line}\n`);
    }
  });
  stream.on('end', () => {
    if (buffer.length > 0) {
      target.write(`\x1b[${colorCode}m[${label}]\x1b[0m ${buffer}\n`);
    }
  });
}

/**
 * Terminate a child process tree cleanly across Windows and POSIX.
 */
function killTree(child) {
  if (!child.pid || child.killed) return;
  if (isWin) {
    spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
      stdio: 'ignore',
    });
  } else {
    child.kill('SIGTERM');
  }
}

function shutdown(exitCode = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  for (const child of children) {
    killTree(child);
  }
  process.exit(exitCode);
}

function startService(label, colorCode, command, args, cwd) {
  const child = spawn(command, args, {
    cwd,
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  children.push(child);
  pipeWithPrefix(child.stdout, label, colorCode, process.stdout);
  pipeWithPrefix(child.stderr, label, colorCode, process.stderr);

  child.on('error', (err) => {
    console.error(`[${label}] Failed to start: ${err.message}`);
    shutdown(1);
  });

  child.on('exit', (code) => {
    if (!shuttingDown) {
      console.log(`\n[${label}] exited with code ${code ?? 0}. Stopping all services...`);
      shutdown(code ?? 0);
    }
  });

  return child;
}

process.on('SIGINT', () => shutdown(0));
process.on('SIGTERM', () => shutdown(0));

console.log('Starting Backend (http://localhost:8001) and Frontend (http://localhost:5173)...');
console.log('Press Ctrl+C to stop both.\n');

startService('backend', '36', pythonCmd, ['app.py'], backendDir);
if (isWin) {
  startService('frontend', '35', 'cmd.exe', ['/c', 'npm', 'run', 'dev'], frontendDir);
} else {
  startService('frontend', '35', 'npm', ['run', 'dev'], frontendDir);
}
