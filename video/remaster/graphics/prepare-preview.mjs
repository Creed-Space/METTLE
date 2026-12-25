// From graphics/: install the locked GSAP dependency, then npm run preview:prepare.
// Only expose individual images, never the entire production assets directory.
import { createHash } from 'node:crypto';
import { lstatSync, mkdirSync, readFileSync, readlinkSync, symlinkSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const project = join(root, 'hyperframes');
const checkOnly = process.argv.includes('--check');
const links = new Map();
const stat = path => lstatSync(path, { throwIfNoEntry: false });
const digest = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const assets = join(project, 'assets');
if (!stat(project)?.isDirectory() || (stat(assets) && !stat(assets).isDirectory())) {
  throw new Error('Expected local Hyperframes project and asset directories');
}

function plan(name, source, expected) {
  if (!stat(source)?.isFile() || digest(source) !== expected) {
    throw new Error('Missing or changed preview input: ' + source);
  }
  const dest = join(project, name);
  const target = relative(dirname(dest), source);
  const entry = stat(dest);
  if (!entry) {
    if (checkOnly) throw new Error('Missing preview link: ' + name);
    links.set(dest, target);
  } else if (!entry.isSymbolicLink() || readlinkSync(dest) !== target) {
    throw new Error('Unexpected preview entry, refusing to overwrite: ' + name);
  }
}

plan('gsap.min.js', join(root, 'node_modules/gsap/dist/gsap.min.js'),
  '92bb9a96476f983d212a2bc4f54c889039c1696dd4461d40a736860938570fbb');  // pragma: allowlist secret
const art = {
  instrument: 'e5691c9d71f46c66bf7ccbbf4165ce3e185925a1af705d89b77d922412d9fd96',  // pragma: allowlist secret
  ledger: '7a30086da900dd17c78f836128fdad513806ea3f5b9a1a0a069f22be89664234',  // pragma: allowlist secret
  'ledger-tablet': '5533695045082bbc438dbf1bb59490f135c650caad6f464c0812bc1816a68ec7',  // pragma: allowlist secret
  observatory: 'f35cfc8509aa67f4e65efb14591924e2cbce979ff008f4b4011b2ef0437239cf',  // pragma: allowlist secret
};
for (const [key, hash] of Object.entries(art)) {
  const name = key + '-keyframe.png';
  const source = join(root, '../../build/remaster/assets', name);
  // The original vector-only composition is supported on source-only checkouts.
  if (!stat(source) && !stat(join(assets, name)) && !checkOnly) {
    console.warn('Optional art unavailable:', name);
    continue;
  }
  plan('assets/' + name, source, hash);
}

for (const [dest, target] of links) {
  if (dirname(dest) === assets && !stat(assets)) mkdirSync(assets);
  symlinkSync(target, dest);
}
console.log(checkOnly ? 'Verified GSAP and four original keyframes' : 'Created preview links: ' + links.size);
