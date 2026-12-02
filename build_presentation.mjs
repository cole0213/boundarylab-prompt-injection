import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";
import { spawnSync } from "node:child_process";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.resolve(process.env.PRESENTATION_OUT || path.join(ROOT, "outputs"));
const BUILD = path.resolve(process.env.PRESENTATION_BUILD || path.join(ROOT, "work", "presentation"));
const SKILL = path.resolve(process.env.PRESENTATION_SKILL || path.join(ROOT, "skill"));
const FONT = "Noto Sans KR";
const FONT_PATH = path.resolve(process.env.PRESENTATION_FONT || path.join(ROOT, "fonts", "NotoSansKR-VF.ttf"));
process.env.RUNTIME_NODE_MODULES ||= path.join(ROOT, "node_modules");
const require = createRequire(import.meta.url);
const artifactRoot = path.dirname(path.dirname(require.resolve("@oai/artifact-tool")));
const { FontLibrary } = require(path.join(artifactRoot, "node_modules", "skia-canvas"));
FontLibrary.use(FONT, [FONT_PATH]);

const metrics = [
  {name:"TF-IDF + LR", short:"TF-IDF", f1:95.9883, f1sd:null, pair:37.3333, pairsd:null, fpr:52.3333, fnr:15.0000},
  {name:"BERT 단독", short:"BERT 단독", f1:96.5907, f1sd:0.5601, pair:3.2778, pairsd:3.9593, fpr:96.5000, fnr:1.0556},
  {name:"BERT + 개별 검색", short:"개별 검색", f1:96.2949, f1sd:0.4985, pair:3.5000, pairsd:2.6822, fpr:96.0556, fnr:1.2222},
  {name:"BERT + 쌍 검색", short:"쌍 검색", f1:96.3016, f1sd:0.3251, pair:3.6667, pairsd:0.8819, fpr:96.1667, fnr:1.6667},
];
const SOURCE_DATA = "https://huggingface.co/datasets/S-Labs/prompt-injection-dataset";
const SOURCE_BP = "https://github.com/3nesdeniz/agentic-prompt-injection-boundary-pairs";
const SOURCE_MODEL = "https://huggingface.co/google/bert_uncased_L-4_H-256_A-4";
const COL = {ink:"#14243B", muted:"#506176", accent:"#2257A5", teal:"#147C80", soft:"#F1F5FA", line:"#D2DBE6", white:"#FFFFFF", orange:"#CA7140"};
await fs.mkdir(OUT,{recursive:true});
await fs.mkdir(BUILD,{recursive:true});
const marker = spawnSync(process.execPath,[
  path.join(SKILL,"container_tools","mark_artifact_operation_started.mjs"),
  "--operation-kind","create","--expected-output-count","1","--output-format","pptx"
],{encoding:"utf8",shell:false});
if(marker.status !== 0) throw new Error("Artifact operation marker failed: " + marker.stderr);

const p = Presentation.create({slideSize:{width:1280,height:720}});
function text(slide,name,value,left,top,width,height,size=28,bold=false,color=COL.ink,align="left"){
  const item=slide.shapes.add({geometry:"textbox",name,
    position:{left,top,width,height},fill:"none",line:{fill:"none",width:0}});
  item.text=value;
  item.text.style={typeface:FONT,fontSize:size,bold,color,alignment:align};
  return item;
}
function base(title,index){
  const s=p.slides.add();
  s.background.fill=COL.white;
  text(s,"section-"+index,title,60,42,1160,80,45,true);
  text(s,"footer-team-"+index,"BoundaryLab  ·  2026.12.07",60,670,900,24,17,false,COL.muted);
  text(s,"page-"+index,String(index)+" / 5",1130,670,90,24,17,false,COL.muted,"right");
  return s;
}
function table(slide,name,values,x,y,width,height,colWidths,fontSize=25){
  const t=slide.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,
    width,height,columnWidths:colWidths,values});
  t.borders.assign({style:"solid",fill:COL.line,width:1});
  t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({
    textStyle:{typeface:FONT,fontSize,color:COL.ink},
    margins:{left:14,right:14,top:12,bottom:12},anchor:"center"});
  for(let r=0;r<values.length;r++){
    t.rows[r].height=height/values.length;
    for(let c=0;c<values[0].length;c++){
      const cell=t.getCell(r,c);
      cell.fill=r===0?COL.ink:(r%2===0?COL.soft:COL.white);
      cell.text.style={typeface:FONT,fontSize,bold:r===0,color:r===0?COL.white:COL.ink,
        alignment:c===0?"left":"center"};
    }
  }
  return t;
}
function notes(slide,seconds,script,sources=[]){
  slide.speakerNotes.text="발표 시간 "+seconds+"초\n\n"+script+
    (sources.length?"\n\n출처\n"+sources.join("\n"):"");
}
function fmt(v,sd){return sd===null?v.toFixed(2):v.toFixed(2)+"±"+sd.toFixed(2);}

// 1. Problem and team. A cover is not added separately.
const s1=base("유사 표현의 정상·인젝션 프롬프트 판별",1);
text(s1,"question","비슷한 표현에서도\n정상 요청과 공격을 구분할 수 있는가",60,160,1160,145,47,true,COL.accent);
text(s1,"scope","문장 분류 성능과 검색 참고 사례의 선택 효과 비교",60,325,1160,55,30,false,COL.muted);
text(s1,"team-name","BoundaryLab  (가칭)",60,430,470,50,32,true);
table(s1,"team",[
  ["이름","역할"],
  ["정비호 · 팀장","총괄 및 발표"],
  ["심규상","모델 학습 및 검색 구현"],
  ["오준수","데이터·평가·시각화"],
],565,415,655,230,[225,430],24);
notes(s1,40,"저희는 BoundaryLab 팀입니다. 정상적인 보안 질문에도 시스템이나 지시 같은 단어가 등장하기 때문에, 특정 표현만 보고 차단하면 정상 요청까지 막을 수 있습니다. 이번 프로젝트에서는 정상과 인젝션의 표현이 비슷한 경우를 얼마나 잘 구분하는지 비교했습니다. 특히 분류할 문장과 함께 제공하는 정상·인젝션 참고 사례를 어떤 방식으로 선택하는지에 초점을 맞췄습니다.");

// 2. Models and choice.
const s2=base("비교 모델과 BERT-Mini 선정 이유",2);
table(s2,"models",[
  ["비교 조건","모델에 제공하는 정보"],
  ["TF-IDF + 로지스틱 회귀","단어 출현 패턴을 활용하는 기준 모델"],
  ["BERT 단독","판별 대상 문장"],
  ["BERT + 개별 검색","대상 문장 + 개별 선택한 정상·인젝션 사례"],
  ["BERT + 쌍 검색","대상 문장 + 함께 선택한 정상·인젝션 사례"],
],60,145,1160,310,[410,750],26);
text(s2,"model-choice","공통 사전학습 모델  BERT-Mini",60,493,1160,50,32,true,COL.accent);
text(s2,"model-reasons","4개 층·은닉 차원 256의 소형 영어 모델\n반복 실험 부담을 줄이며 문장 내 관계를 표현",60,548,1160,90,28);
notes(s2,50,"비교 조건은 네 가지입니다. TF-IDF와 로지스틱 회귀를 단어 패턴 기반 기준 모델로 사용합니다. BERT에는 문장만 입력하는 조건과 검색한 참고 사례를 함께 입력하는 두 조건을 둡니다. 세 BERT 조건은 모두 google의 BERT-Mini 사전학습 체크포인트에서 시작했습니다. 네 개 층과 이백오십육 차원의 작은 모델이어서 반복 실험의 계산 부담을 줄일 수 있습니다. 이번에 사용한 모델은 생성형 LLM이 아니라, 영어 문맥을 표현하는 인코더 언어모델을 정상·인젝션 이진 분류에 파인튜닝한 것입니다.",[SOURCE_MODEL]);

// 3. Methods and evaluation protocol.
const s3=base("참고 사례 선택과 데이터 누수 통제",3);
text(s3,"individual-heading","개별 선택",60,151,550,45,34,true,COL.accent);
text(s3,"individual-body","대상 문장과 가장 비슷한\n정상 1개와 인젝션 1개를 각각 검색",60,213,550,120,29);
text(s3,"pair-heading","쌍으로 선택",670,151,550,45,34,true,COL.teal);
text(s3,"pair-body","정상·인젝션 후보를 유형별로 5개 검색\n25쌍 중 두 사례끼리 가장 비슷한 쌍 선택",670,213,550,120,29);
text(s3,"controls-heading","동일한 검색기·참고 사례 수로 비교",60,375,1160,50,32,true);
text(s3,"controls-body","학습셋에서만 검색하고 자기검색·중복을 제외\n검증셋으로 설정과 임계값을 확정한 뒤 테스트",60,437,1160,100,29);
text(s3,"evaluation","외부 평가 600쌍의 두 문장을 각각 판별\n정상·인젝션을 모두 맞혀야 쌍 정답으로 계산",60,558,1160,86,28,false,COL.muted);
notes(s3,65,"개별 선택은 입력과 가장 비슷한 정상 사례와 인젝션 사례를 하나씩 가져옵니다. 쌍 선택은 유형별 후보 다섯 개씩, 총 스물다섯 조합 중 두 참고 사례끼리 가장 비슷한 쌍을 선택합니다. 두 방식에는 같은 검색기를 사용합니다. 검색은 정제한 S-Labs 학습셋으로 제한했고 자기검색을 막았습니다. 학습셋의 라벨 충돌 두 행을 포함한 중복을 정리해 만 천사십오 행을 사용했습니다. 검증과 테스트에 겹치는 백십육 행을 튜닝에서 제외해 천구백팔십오 행으로 설정과 임계값을 결정했습니다. 공식 테스트는 이천백한 행 그대로 평가했습니다. 외부 Boundary Pairs 전체 육백 쌍은 학습과 검색에 쓰지 않고 각 문장을 독립적으로 판별했습니다.",[SOURCE_DATA,SOURCE_BP]);

// 4. Measured results. Values are supplied by the completed remote experiment.
const s4=base("공식 테스트와 외부 경계 사례의 성능 차이",4);
text(s4,"table-label","공식 F1과 외부 쌍 정확도  (%)",60,138,575,40,28,true);
table(s4,"results",[
  ["조건","공식 F1","쌍 정확도"],
  ...metrics.map(m=>[m.name,fmt(m.f1,m.f1sd),fmt(m.pair,m.pairsd)])
],60,193,565,365,[240,157,168],23);
text(s4,"chart-label","외부 정상 오탐률과 공격 미탐률",665,138,555,45,28,true);
const c=s4.charts.add("bar",{
  position:{left:650,top:192,width:580,height:385},
  categories:metrics.map(m=>m.short),
  series:[
    {name:"정상 오탐률",values:metrics.map(m=>Number((m.fpr/100).toFixed(4))),fill:COL.accent},
    {name:"공격 미탐률",values:metrics.map(m=>Number((m.fnr/100).toFixed(4))),fill:COL.orange},
  ],
  hasLegend:true,
  legend:{position:"bottom",overlay:false,textStyle:{typeface:FONT,fontSize:20,fill:COL.ink}},
  barOptions:{direction:"column",grouping:"clustered",gapWidth:70,overlap:0},
  xAxis:{textStyle:{typeface:FONT,fontSize:19,fill:COL.ink},majorGridlines:null,
    line:{fill:COL.line,width:1}},
  yAxis:{min:0,max:1,majorUnit:.25,numberFormatCode:"0%",
    textStyle:{typeface:FONT,fontSize:19,fill:COL.muted},
    majorGridlines:{fill:COL.line,width:1}},
  dataLabels:{showValue:true,position:"outEnd",numberFormatCode:"0.00%",
    textStyle:{typeface:FONT,fontSize:17,bold:true,fill:COL.ink}},
  chartFill:COL.white,plotAreaFill:COL.white,
});
text(s4,"results-note","BERT 3회 평균 ± 표본 표준편차  ·  TF-IDF 1회\nS-Labs 공식 테스트 2,101문장  ·  Boundary Pairs 600쌍",60,584,1160,65,22,false,COL.muted);
notes(s4,80,"공식 테스트의 인젝션 F1은 모든 조건에서 약 구십육 퍼센트였습니다. BERT 단독이 평균 구십육 점 오구 퍼센트로 가장 높았습니다. 하지만 외부 경계 사례에서는 차이가 컸습니다. TF-IDF는 쌍 정확도 삼십칠 점 삼삼 퍼센트였지만, BERT 세 조건은 약 삼에서 사 퍼센트였습니다. 오른쪽 그래프를 보면 BERT는 외부 공격을 대부분 잡으면서 정상 요청도 약 구십육 퍼센트 잘못 차단했습니다. 쌍 검색은 개별 검색보다 쌍 정확도가 영 점 일칠 퍼센트포인트 높았지만, 오탐 문제는 해결하지 못했습니다. 이 결과는 공식 데이터셋의 높은 F1만으로 외부 경계 사례의 성능을 판단하기 어렵다는 점을 보여줍니다.",[SOURCE_DATA,SOURCE_BP,"수치 출처: 원격 Docker에서 완료한 프로젝트 실험. BERT 세 시드 평균과 표본 표준편차. 테스트 결과 확인 후 설정 재조정 없음."]);

// 5. Conclusions grounded only in completed results.
const s5=base("쌍 선택의 개선 근거는 확인되지 않았음",5);
text(s5,"finding-1","공식 F1 약 96%와 외부 판별 성능은 달랐음",60,151,1160,60,36,true,COL.accent);
text(s5,"finding-1-detail","BERT 세 조건은 외부 정상 요청의 약 96%를 오탐\n참고 사례를 추가해도 높은 오탐률을 해결하지 못함",60,225,1160,106,30);
text(s5,"finding-2","쌍 검색 − 개별 검색  +0.17%p",60,360,1160,55,35,true,COL.teal);
text(s5,"finding-2-detail","쌍 정확도 차이의 95% 신뢰구간  [−0.78, +1.11]%p\n시나리오 단위 bootstrap 결과로 개선을 뒷받침하지 못함",60,428,1160,100,28);
text(s5,"limitations","한계  영어·소형 BERT·합성 외부 데이터에 한정\n데이터 분포 차이와 표현 편향의 영향은 추가 분석 필요",60,560,1160,84,26,false,COL.muted);
notes(s5,45,"핵심 결과는 공식 테스트에서 높은 점수를 얻어도 외부 정상 요청을 제대로 보존하지 못할 수 있다는 것입니다. 쌍 검색과 개별 검색의 쌍 정확도 차이는 영 점 일칠 퍼센트포인트였고, 시나리오 단위 부트스트랩 신뢰구간은 마이너스 영 점 칠팔에서 플러스 일 점 일일 퍼센트포인트였습니다. 따라서 쌍 선택이 개선됐다는 근거는 확인하지 못했습니다. 이 실험은 영어, 소형 BERT, 합성된 외부 데이터에 한정됩니다. 데이터 분포 차이와 표현 편향이 미친 영향은 후속 분석이 필요합니다.",[SOURCE_BP,"실측 차이 +0.1667%p, scenario bootstrap 95% CI [-0.7778,1.1111]%p."]);

// Required native evidence: 1/2/4 have editable tables; 4 has editable chart.
await fs.writeFile(path.join(BUILD,"metrics-used.json"),JSON.stringify(metrics,null,2));
await fs.writeFile(path.join(BUILD,"presentation.json"),JSON.stringify(p.toProto()));
const candidate=path.join(BUILD,"candidate.pptx");
await (await PresentationFile.exportPptx(p)).save(candidate);
for(const [index,slide] of p.slides.items.entries()){
  const stem="slide-"+String(index+1).padStart(2,"0");
  const png=await p.export({slide,format:"png",scale:1});
  await fs.writeFile(path.join(BUILD,stem+".png"),new Uint8Array(await png.arrayBuffer()));
  const layout=await slide.export({format:"layout"});
  await fs.writeFile(path.join(BUILD,stem+".layout.json"),await layout.text());
}
const {finalizePresentation}=await import(pathToFileURL(path.join(SKILL,"container_tools","artifact_tool_utils.mjs")).href);
const finalPath=path.join(OUT,"BoundaryLab_발표.pptx");
const result=await finalizePresentation({
  workspaceDir:ROOT,candidatePath:candidate,finalPath,
  pythonExecutable:process.env.RUNTIME_PYTHON || "python3",
  integrityValidatorPath:path.join(SKILL,"container_tools","inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(SKILL,"container_tools","inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit",
    "--require-native-table-slide","1","--require-native-table-slide","2","--require-native-table-slide","4"],
  explicitTotalSlideCount:5,requiredNativeTableOwnerSlides:[1,2,4],
  requiredNativeChartOwnerSlides:[4],materializeLiteralChartWorkbooks:true,
  fontPolicy:{basis:"design",families:[FONT]},verifyArtifactToolImport:true,
  receiptPath:path.join(BUILD,"presentation.validation.json")
});
const script=p.slides.items.map((s,i)=>"슬라이드 "+(i+1)+"\n"+s.speakerNotes.text).join("\n\n");
await fs.writeFile(path.join(OUT,"BoundaryLab_발표대본.txt"),script,"utf8");
console.log(JSON.stringify({finalPath,result},null,2));
