// Publish only the requested report and its generated scientific figures.
import {createOverleafClient} from '/mnt/afs/overleaf-web-mcp/dist/sdk.js';
import {readFile,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {resolve,dirname} from 'node:path';
import {createHash} from 'node:crypto';
const root=resolve(dirname(fileURLToPath(import.meta.url)),'..');
process.env.OVERLEAF_COOKIE_JAR_FILE='/mnt/afs/.overleaf-web-mcp/cookies.txt';
const projectId='6b116b8a6ec9babd1904677d';
const filePath='实验报告模板.tex';
const c=await createOverleafClient();
try{
 const source=await readFile(root+'/report/report.tex','utf8');
 const original=await readFile(root+'/report/template.original.tex','utf8');
 const preamble=s=>s.split('\\begin{document}')[0];
 const headings=s=>JSON.stringify(s.match(/\\(?:sub)*section\{[^}]*\}/g));
 if(preamble(source)!==preamble(original)||headings(source)!==headings(original))throw Error('Local template invariants failed');
 const live=await c.readFile({projectId,filePath});
 if(preamble(live.content)!==preamble(original)||headings(live.content)!==headings(original))throw Error('Remote template changed: inspect before publishing');
 let last=null;
 try{last=await readFile(root+'/report/last-published.tex','utf8');}catch{}
 if(live.content!==original&&live.content!==source&&live.content!==last)throw Error('Remote content was edited since original snapshot; read and reconcile first');
 await writeFile(root+'/artifacts/overleaf-before-report.json',JSON.stringify(live,null,2));
 const tree=await c.getProjectTree({projectId});
 if(!tree.entities.some(e=>e.path==='figures'&&e.type==='folder'))console.log('FOLDER',JSON.stringify(await c.manageEntity({projectId,action:'create_folder',path:'figures'})));
 const figures=['training_dynamics','performance','design_decoding','error_patterns','attention_maps'];
 for(const name of figures){
  const old=tree.entities.find(e=>e.path===`figures/${name}.pdf`);
  const input={projectId,localPath:`${root}/report/figures/${name}.pdf`,destinationFolderPath:'figures'};
  if(old?.hash)input.expectedHash=old.hash;
  console.log('UPLOAD',name,JSON.stringify(await c.uploadFile(input)));
 }
 if(live.content!==source)console.log('WRITE',JSON.stringify(await c.writeFile({projectId,filePath,revision:live.revision,content:source})));
 await writeFile(root+'/report/last-published.tex',source);
 console.log('SETTINGS',JSON.stringify(await c.updateProjectSettings({projectId,rootFilePath:filePath,compiler:'xelatex'})));
 const build=await c.compileProject({projectId});
 await writeFile(root+'/results/overleaf_build.json',JSON.stringify(build,null,2));
 console.log('BUILD',JSON.stringify(build.summary));
 if(!build.summary.builtCleanly)throw Error('Overleaf build has errors; inspect saved summary');
 console.log('DOWNLOAD',JSON.stringify(await c.downloadCompileOutput({projectId,buildRef:build.buildRef,localPath:root+'/report/report.pdf',overwrite:true})));
 const verified=await c.readFile({projectId,filePath});
 if(verified.content!==source)throw Error('Remote source differs after publishing');
 await writeFile(root+'/results/overleaf_verify.json',JSON.stringify({projectId,filePath,time:new Date().toISOString(),remote_source_identical:true,source_sha256:createHash('sha256').update(verified.content).digest('hex')},null,2));
 console.log('REMOTE_SOURCE_VERIFIED',true);
}finally{await c.close();}
