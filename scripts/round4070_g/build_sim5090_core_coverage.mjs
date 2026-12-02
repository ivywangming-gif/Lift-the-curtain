// Artifact-tool authored flat CSV; scientific counts come from native audit JSON.
import fs from 'node:fs/promises';
import { Workbook } from '/home/ivy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const root='/home/ivy/curtein/round4070-g-5090';
const source=JSON.parse(await fs.readFile(`${root}/outputs/round4070_comprehensive_traversability/sim5090_core_v1/scene56_coverage_source.json`,'utf8'));
const workbook=Workbook.create();const sheet=workbook.worksheets.add('Core56');
const matrix=[source.columns,...source.rows.map(row=>source.columns.map(k=>row[k]??''))];
sheet.getRange('A1').write(matrix);
await workbook.recalculate();
const letters=n=>{let s='';while(n){n--;s=String.fromCharCode(65+n%26)+s;n=Math.floor(n/26);}return s;};
const values=sheet.getRange(`A1:${letters(source.columns.length)}${matrix.length}`).values;
if(values.length!==57||new Set(values.slice(1).map(r=>r[0])).size!==56)throw Error('Original 56 scene row verification failed');
const escape=v=>{const s=String(v??'');return /[",\r\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s;};
const output=`${root}/research/round4070_comprehensive_traversability/sim5090_core_v1/SCENE56_COVERAGE.csv`;
await fs.writeFile(output,values.map(r=>r.map(escape).join(',')).join('\n')+'\n');
const inspect=await workbook.inspect({kind:'region',sheetId:'Core56',range:'A1:F9',maxChars:1800});
console.log(inspect.ndjson??JSON.stringify(inspect));console.log(output);
