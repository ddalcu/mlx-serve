import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import http from 'node:http';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const launcher = fileURLToPath(new URL('../scripts/launch-with-residents.sh', import.meta.url));
const fixture = fileURLToPath(import.meta.url);
const chat = 'fictional-chat';
const encoder = 'fictional-encoder';
const speech = 'fictional/speech';

function fixtureServer() {
    const settings = JSON.parse(process.env.FICTIONAL_PRELOAD);
    const args = process.argv.slice(3);
    const ready = (id) => ({ id, loaded: true, state: 'ready' });
    const models = [ready(settings.defaultId ?? chat)];
    if (settings.defaultId) models.push(ready(chat));
    for (const id of [encoder, speech]) {
        models.push(settings.resident && id === encoder ? ready(id) : { id, loaded: false, state: 'unloaded' });
    }
    const report = (record) => process.stdout.write(JSON.stringify(record) + '\n');
    if (settings.foreignListener) {
        setInterval(() => {}, 1000);
        return;
    }

    http.createServer(async (request, response) => {
        const send = (body) => response.end(JSON.stringify(body));
        if (request.url === '/v1/models' && request.method === 'GET') {
            return send({ data: models });
        }
        const chunks = [];
        for await (const chunk of request) chunks.push(chunk);
        const body = JSON.parse(Buffer.concat(chunks).toString());
        report(body);
        const id = body.model;
        if (request.url !== '/v1/load-model' || request.method !== 'POST' ||
            body.default !== false || ![encoder, speech].includes(id) || settings.refuse === id) {
            response.statusCode = 503;
            return send({ error: 'fictional refusal' });
        }
        const row = ready(id);
        if (!settings.hideLoad) models[models.findIndex((model) => model.id === id)] = row;
        if (settings.replaceDefault) models[0] = ready('different-chat');
        return send({ model: row });
    }).listen(Number(args[args.indexOf('--port') + 1]), settings.listenHost ?? '127.0.0.1', () => {
        report({ pid: process.pid, args });
    });
}

async function run(t, settings = {}) {
    let foreignConnections = 0;
    const foreign = http.createServer((_, response) => {
        foreignConnections += 1;
        response.end('{}');
    });
    foreign.listen(0, '127.0.0.1');
    await once(foreign, 'listening');
    const { port } = foreign.address();
    const closeForeign = () => new Promise((resolve) => foreign.close(resolve));
    if (settings.foreignListener) t.after(closeForeign);
    else await closeForeign();

    const args = ['--model', 'fictional-checkpoint', '--serve', '--host', '127.0.0.1', '--port', String(port)];
    const child = spawn('/bin/sh', [launcher, '4', chat, encoder, speech, '--',
        process.execPath, fixture, '--fixture', ...args], {
        env: { ...process.env, FICTIONAL_PRELOAD: JSON.stringify(settings) },
        stdio: ['ignore', 'pipe', 'pipe'],
    });
    const closed = once(child, 'close');
    t.after(async () => {
        child.kill();
        await closed;
    });
    let stdout = '';
    child.stdout.on('data', (chunk) => { stdout += chunk; });
    const diagnostic = await new Promise((resolve, reject) => {
        let stderr = '';
        const timeout = setTimeout(() => reject(new Error('No launcher diagnostic: ' + stderr)), 15000);
        child.stderr.on('data', (chunk) => {
            stderr += chunk;
            const line = stderr.split('\n').slice(0, -1).find((line) => line.startsWith('resident preload: '));
            if (line) {
                clearTimeout(timeout);
                resolve(line);
            }
        });
        child.once('close', () => {
            clearTimeout(timeout);
            reject(new Error('Launcher exited: ' + stderr));
        });
    });
    const records = stdout.trim().split('\n').filter(Boolean).map((line) => JSON.parse(line));
    const native = records.find((record) => record.pid);
    if (native) assert.deepEqual(native, { pid: child.pid, args });
    return { diagnostic, native, writes: records.filter((record) => record.model), foreignConnections };
}

if (process.argv[2] === '--fixture') {
    fixtureServer();
} else {
    test('loads companions in order and keeps the native PID and arguments', async (t) => {
        const result = await run(t);
        assert.ok(result.native);
        assert.equal(result.diagnostic, 'resident preload: companions ready');
        assert.deepEqual(result.writes, [{ model: encoder, default: false }, { model: speech, default: false }]);
    });

    test('skips an already resident companion', async (t) => {
        const result = await run(t, { resident: true });
        assert.equal(result.diagnostic, 'resident preload: companions ready');
        assert.deepEqual(result.writes, [{ model: speech, default: false }]);
    });

    for (const [title, options, diagnostic] of [
        ['foreign listener', { foreignListener: true }, 'listener ownership mismatch'],
        ['wildcard listener', { listenHost: '0.0.0.0' }, 'listener ownership mismatch'],
        ['other ready default', { defaultId: 'different-chat' }, 'configured chat is not the ready default'],
    ]) {
        test('refuses ' + title + ' before issuing a load', async (t) => {
            const result = await run(t, options);
            assert.equal(result.diagnostic, 'resident preload: ' + diagnostic);
            assert.deepEqual(result.writes, []);
            assert.equal(result.foreignConnections, 0);
        });
    }

    for (const [title, options, diagnostic] of [
        ['load refusal', { refuse: encoder }, 'companion load failed or unconfirmed'],
        ['missing resident row', { hideLoad: true }, 'companion readiness not confirmed'],
        ['changed default', { replaceDefault: true }, 'companion readiness not confirmed'],
    ]) {
        test('stops preloading after ' + title, async (t) => {
            const result = await run(t, options);
            assert.ok(result.native);
            assert.equal(result.diagnostic, 'resident preload: ' + diagnostic);
            assert.deepEqual(result.writes, [{ model: encoder, default: false }]);
        });
    }
}
