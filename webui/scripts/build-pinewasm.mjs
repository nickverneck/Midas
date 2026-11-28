import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { cp, copyFile, mkdir, readdir, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, resolve } from 'node:path';

const exec = promisify(execFile);
const webui = process.cwd();
const source = resolve(homedir(), '.cache/midas-pinewasm/PineWASM');
const output = resolve(webui, 'static/pinewasm');
const revision = 'd5c6ffa662b0f03bd2a81bd9e9a3d934f14d419b';

async function run(command, args, cwd) {
	const result = await exec(command, args, { cwd, maxBuffer: 16 * 1024 * 1024 });
	if (result.stdout) process.stdout.write(result.stdout);
	if (result.stderr) process.stderr.write(result.stderr);
}

await mkdir(dirname(source), { recursive: true });
try { await stat(resolve(source, '.git')); }
catch { await run('git', ['clone', '--filter=blob:none', 'https://github.com/artificial-intelligence-edge/PineWASM.git', source], webui); }
await run('git', ['fetch', '--depth=1', 'origin', revision], source);
await run('git', ['checkout', '--detach', revision], source);
await run('cargo', ['xtask', 'setup'], source);
await run('cargo', ['xtask', 'wasm'], source);

const generated = resolve(source, 'target/wasm-pkg');
const entries = await readdir(generated);
if (!entries.includes('pinewasm.js') || !entries.some((entry) => entry.endsWith('.wasm'))) {
	throw new Error('PineWASM build did not produce its JavaScript loader and WebAssembly module.');
}
await mkdir(output, { recursive: true });
for (const entry of entries) await cp(resolve(generated, entry), resolve(output, entry), { recursive: true, force: true });
await copyFile(resolve(source, 'LICENSE'), resolve(output, 'LICENSE'));
await copyFile(resolve(source, 'NOTICE'), resolve(output, 'NOTICE'));
console.log(`Built PineWASM ${revision} into ${output}`);
