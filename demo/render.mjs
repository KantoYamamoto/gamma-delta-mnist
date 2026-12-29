// Run "python -m demo.prepare" first. No network or user browser profile is used.
import {chromium} from 'playwright-core';
import {spawn,execFileSync} from 'node:child_process';
import {readFileSync,writeFileSync} from 'node:fs';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {join} from 'node:path';
import {once} from 'node:events';

const base = fileURLToPath(new URL('../',import.meta.url));
const tmp = join(base,'.work','demo');
const template = readFileSync(join(base,'demo','demo.html'),'utf8');
const preview = process.argv.includes('--preview');
const models = new Map([
  ['numpy18','numpy18'], ['transformed18','transformed18'],
  ['sketch','gamma-m'], ['paired','delta-m']
]);
const requested = process.argv.slice(2).filter(arg=>arg!=='--preview');
for(const name of requested) {
  if(!models.has(name)) throw new Error('Unknown model: '+name);
}
const python = process.env.PYTHON || join(base,'.venv','bin','python');
const ffmpeg = execFileSync(python,['-c','import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],{encoding:'utf8'}).trim();
const browser = await chromium.launch({
  channel: 'chrome', headless:true, args:['--disable-background-networking','--force-color-profile=srgb']
});
try {
  const page = await browser.newPage({viewport:{width:1080,height:1080},offline:true});
  page.on('pageerror',e=>{throw e});
  for(const [name,filename] of models) {
    if(requested.length && !requested.includes(name)) continue;
    const json = readFileSync(join(tmp,name+'.json'),'utf8');
    const {size,order,fps,symbol} = JSON.parse(json);
    const file = join(tmp,filename);
    writeFileSync(file+'.html',template.replace('/* DATA */',()=>json));
    await page.goto(pathToFileURL(file+'.html').href+'#render');
    await page.evaluate(()=>document.fonts.ready);
    const cache = new Map();
    async function grab(frame) {
      const key = order[frame];
      if(!cache.has(key)) {
        const png = await page.evaluate(n=>{
          render(n);
          return document.getElementById('screen').toDataURL('image/png').split(',')[1];
        },frame);
        cache.set(key,Buffer.from(png,'base64'));
      }
      return cache.get(key);
    }
    if(preview) {
      for(const frame of [0,14,21,80,136,150,243,295]) {
        writeFileSync(join(tmp,name+'-'+frame+'.png'),await grab(frame));
      }
      continue;
    }
    const ff = spawn(ffmpeg,[
      '-hide_banner','-loglevel','error','-y','-f','image2pipe','-vcodec','png',
      '-framerate',String(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','medium',
      '-pix_fmt','yuv420p','-vf','scale=out_color_matrix=bt709','-colorspace','bt709',
      '-color_trc','bt709','-color_primaries','bt709','-profile:v','high','-level:v','4.1',
      '-crf','14','-maxrate','8M','-bufsize','12M','-g',String(fps*2),'-movflags','+faststart',
      '-metadata','title='+symbol+' · MNIST in '+size+' bytes',
      '-metadata','comment=MNIST images by Y. LeCun, C. Cortes and C. J. C. Burges. Enlarged, inverted and animated with estimated pen paths. CC BY-SA 3.0 https://creativecommons.org/licenses/by-sa/3.0/',
      file+'.mp4'
    ],{stdio:['pipe','inherit','inherit']});
    const finished = once(ff,'close');
    try {
      for(let n=0;n<order.length;n++) {
        if(!ff.stdin.write(await grab(n))) await once(ff.stdin,'drain');
      }
    } finally {ff.stdin.end();}
    if((await finished)[0]!==0) throw new Error('FFmpeg failed');
    execFileSync(ffmpeg,[
      '-loglevel','error','-y','-i',file+'.mp4','-filter_complex',
      'scale=756:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',
      '-loop','0',file+'.gif'
    ]);
    console.log(file+' (.html, .mp4, .gif), '+order.length+' frames, '+order.length/fps+' seconds');
  }
} finally {
  await browser.close();
}
