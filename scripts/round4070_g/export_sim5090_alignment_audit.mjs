// CSV authored/recalculated via artifact-tool; native analysis remains JSON.
import fs from 'node:fs/promises';
import {Workbook} from '/home/ivy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const root='/home/ivy/curtein/round4070-g-5090';
const source=process.argv[2]??`${root}/outputs/round4070_comprehensive_traversability/sim5090_core_v1/alignment_audit_csv_source.json`;
const target=process.argv[3]??`${root}/research/round4070_comprehensive_traversability/sim5090_core_v1/BIMANUAL_ALIGNMENT_FULL_AUDIT.csv`;
const s=JSON.parse(await fs.readFile(source,'utf8'));
const w=Workbook.create(),sh=w.worksheets.add('Alignment');
const rows=[s.columns,...s.rows.map(r=>s.columns.map(k=>r[k]??''))];sh.getRange('A1').write(rows);await w.recalculate();
const letters=n=>{let a='';while(n){n--;a=String.fromCharCode(65+n%26)+a;n=Math.floor(n/26)}return a};
const values=sh.getRange(`A1:${letters(s.columns.length)}${rows.length}`).values;
if(values.length!==rows.length||new Set(values.slice(1).map(r=>r[0])).size!==s.rows.length)throw Error('Audit rows dropped/duplicated');
const esc=v=>{const s=String(v??'');return /[",\r\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s};
await fs.writeFile(target,values.map(r=>r.map(esc).join(',')).join('\n')+'\n');
console.log(JSON.stringify({rows:s.rows.length,columns:s.columns.length,verified:true}));
