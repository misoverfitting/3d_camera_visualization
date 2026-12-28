import React, { useEffect, useState } from 'react';
import { Alert, ImageBackground, Pressable, SafeAreaView, ScrollView, StyleSheet, Text, View } from 'react-native';
import { requireNativeModule, requireNativeViewManager } from 'expo-modules-core';
import RimTest from './RimTest';
import { useFonts } from 'expo-font';
import { StatusBar } from 'expo-status-bar';
import { brand, Button, TareLogo } from './Brand';

type Demo = { stage: 'idle' | 'capturing' | 'done'; views: number; taps: number; coverage: number; tableSet?: boolean; tableOffsetMm?: number; tableCheckMm?: number; cameraOnly?: boolean; setupStep?: 'table' | 'plate' | 'capture'; coveredCellsByBand?: number[]; coverageCells?: boolean[][]; imageBuildFailures?: number; fitReady?: boolean; rejections?: Record<string, number>; fitting: boolean; spots: number; hint?: string; fitError?: string; rim?: { diameterMm: number; heightMm: number; support: number; lengthMm?: number; widthMm?: number }; lidar?: { diameterMm: number; heightMm: number }; heightOffsetMm?: number; hasPhoto?: boolean; photo?: { tiltDeg: number; sharpness: number; meanLuma: number; blurry: boolean; dim: boolean; ambientLumens?: number }; food?: Food; probe?: { running: boolean; done: number; total: number }; meal?: Meal };
type Meal = { phase: 'off' | 'waitingStart' | 'eating' | 'endPhoto' | 'measuring' | 'done'; scale?: { name: string; simulated: boolean; grams?: number; steadyG?: number }; startG?: number; endG?: number; addedG: number; eatenG?: number; suggestDone: boolean; lifted: boolean; scanSpreadG: number; events: { type: 'added' | 'lifted'; grams?: number }[]; error?: string; result?: MealResult };
type MealResult = { eatenG: number; kcalLow: number; kcalHigh: number; fatG: number; proteinG: number; carbsG: number; cleanPlate: boolean; unknownG: number; items: { label: string; eatenG: number; fractionLeft: number; kcalLow?: number; kcalHigh?: number; fatG?: number; proteinG?: number }[] };
type FoodSource = 'on-device' | 'claude';
type Food = { phase: 'idle' | 'working' | 'done' | 'failed'; error?: string; source?: FoodSource; model?: string; dish?: { label: string; confidence: number; alternatives: string[]; corrected?: boolean }; saved?: string; savedCount?: number; items: FoodItem[] };
type FoodItem = { label: string; category: string; confidence: number; color: string; points: number; alternatives?: string[]; corrected?: boolean; areaCm2?: number; lengthCm?: number; widthCm?: number; heightCm?: number; footprintHeightCorrected?: boolean; volumeCm3?: number; grams?: number; per100g?: Per100g; maybeBarePlate?: boolean };
type Per100g = { kcalLow: number; kcalHigh: number; fatG: number; proteinG: number; carbsG: number; text: string; proxy?: boolean; assumedRange?: boolean };
type Status = { demo?: Demo; message: string; tracking?: string; frames?: number; recording?: boolean; path?: string; region?: boolean; surfaces?: number; walls?: number; points?: number; saving?: boolean; overlays?: number; overlaysInView?: number; build?: string; depthMode?: 'lidar' | 'multiview'; lidarSupported?: boolean; cloudPoints?: number; tracks?: number };
type CaptureProps = { style: object; recording: boolean; regionSize: number; captureWithoutBox: boolean; resetToken: number; forceMultiView: boolean; demoMode: boolean; cameraOnly: boolean; onStatus: (event: { nativeEvent: Status }) => void };
const CaptureView = requireNativeViewManager<CaptureProps>('TareCapture');
const capture = requireNativeModule<{ shareRecording(path: string): Promise<void>; latestRecording(): Promise<string | null>; demoFinish(): Promise<void>; demoReset(): Promise<void>; demoNudge(deltaMm: number): Promise<void>; demoAdjustTable(deltaMm: number): Promise<void>; demoIdentify(source: FoodSource): Promise<Food>; demoProbe(): Promise<void>; shareFoodScans(): Promise<void>; demoCorrect(index: number | null, label: string | null): Promise<Food>; mealStart(): Promise<void>; mealDone(): Promise<void>; mealPhoto(): Promise<void>; mealClean(): Promise<void>; simScale(action: 'bite' | 'add' | 'lift' | 'putBack'): Promise<void> }>('TareCapture');
type Mode = 'demo' | 'rim' | 'scan';
const MODES: [Mode, string][] = [['demo', 'Plate scan'], ['rim', 'Rim test'], ['scan', '3D capture']];

export default function App() {
  const [fontsLoaded, fontError] = useFonts({
    InstrumentSans: require('./assets/brand/InstrumentSans.ttf'),
    SometypeMono: require('./assets/brand/SometypeMono.ttf'),
  });
  const [recording, setRecording] = useState(false);
  const [status, setStatus] = useState<Status>({ message: 'Allow camera access, then point at bare table beside the plate.' });
  const [path, setPath] = useState<string>();
  const [region, setRegion] = useState(false);
  const [size, setSize] = useState(1);
  const [sharing, setSharing] = useState(false);
  const [captureWithoutBox, setCaptureWithoutBox] = useState(false);
  const [resetToken, setResetToken] = useState(0);
  const [forceMultiView, setForceMultiView] = useState(false);
  const [cameraOnly, setCameraOnly] = useState(false);
  const [mode, setMode] = useState<Mode>('demo');
  useEffect(() => {
    capture.latestRecording().then(saved => { if (saved) setPath(saved); })
      .catch(error => setStatus({ message: `Could not load saved recordings: ${error}` }));
  }, []);
  if (!fontsLoaded && !fontError) return <SafeAreaView style={styles.page}><View style={styles.loading}><TareLogo /></View></SafeAreaView>;
  return <SafeAreaView style={styles.page}>
    <StatusBar style="dark" />
    <View style={styles.topLine} />
    <ImageBackground source={require('./assets/brand/plate-horizon-glow-2.jpg')} imageStyle={{ opacity: 0.18 }} style={styles.header}>
      <View style={styles.headerRow}>
        <View style={styles.logoBlock}>
          <TareLogo width={100} />
          <Text style={styles.buildLabel}>{status.build ? `BUILD ${status.build}` : 'CAPTURE / 03'}</Text>
        </View>
        <View style={styles.tabs} accessibilityRole="tablist">
          {MODES.map(([value, label]) => <Pressable key={value} accessibilityRole="tab" accessibilityLabel={label} accessibilityState={{ selected: mode === value, disabled: recording || !!status.saving }}
            disabled={recording || status.saving} onPress={() => setMode(value)} style={[styles.tab, mode === value && styles.activeTab, (recording || status.saving) && { opacity: 0.4 }]}>
            <Text numberOfLines={2} maxFontSizeMultiplier={1.4} style={[styles.tabLabel, mode === value && styles.activeTabLabel]}>{label}</Text>
          </Pressable>)}
        </View>
      </View>
    </ImageBackground>
    <View style={styles.cameraFrame}>
    <CaptureView style={styles.camera} recording={recording} regionSize={size} captureWithoutBox={captureWithoutBox} resetToken={resetToken} forceMultiView={forceMultiView} demoMode={mode === 'demo'} cameraOnly={cameraOnly} onStatus={({ nativeEvent: e }) => {
      setStatus(e);
      if (e.region !== undefined) setRegion(e.region);
      if (e.recording !== undefined) setRecording(e.recording);
      if (e.path) setPath(e.path);
    }} />
    <View pointerEvents="none" style={styles.cameraTag}><View style={styles.liveDot} /><Text style={styles.cameraTagText}>LIVE / {status.tracking === 'normal' ? 'READY' : 'FINDING SURFACE'}</Text></View>
    </View>
    <ScrollView style={styles.controls} contentContainerStyle={styles.controlsContent} keyboardShouldPersistTaps="handled">
    <Text style={styles.eyebrow}>{mode === 'demo' ? (status.demo?.setupStep === 'table' ? '01 / SET THE TABLE SURFACE' : status.demo?.setupStep === 'plate' ? '02 / SELECT THE PLATE CENTER' : '03 / CAPTURE YOUR PLATE') : mode === 'rim' ? '02 / CHECK THE RIM' : '03 / RECORD A CAPTURE'}</Text>
    <Text accessibilityLiveRegion="polite" style={styles.headline}>{status.message}</Text>
    {mode === 'demo' ? <>
      <DemoPanel demo={status.demo} lidar={status.depthMode === 'lidar' && !status.demo?.cameraOnly} />
      {status.lidarSupported ? <Button title={cameraOnly ? 'Debug: use LiDAR for plates' : 'Debug: fit plates without LiDAR'} disabled={!!status.demo?.fitting || status.demo?.stage === 'capturing'} onPress={() => setCameraOnly(!cameraOnly)} /> : null}
    </> : null}
    {mode === 'rim' ? <RimTest disabled={status.tracking !== 'normal'} /> : null}
    {mode === 'scan' ? <>
    <Text style={styles.copy}>Tracking: {status.tracking || 'initializing'} · Surfaces: {status.surfaces || 0} · Frames: {status.frames || 0}</Text>
    <Text style={styles.copy}>Walls: {status.walls || 0} · Feature points: {status.points || 0}</Text>
    <Text style={styles.copy}>Surface overlays: {status.overlays || 0} · In view: {status.overlaysInView || 0}</Text>
    <Text style={styles.copy}>Depth: {status.depthMode === 'lidar' ? 'LiDAR' : 'multi-view (OpenCV)'} · Cloud points: {status.cloudPoints || 0}{status.depthMode === 'multiview' ? ` · Tracks: ${status.tracks || 0}` : ''}</Text>
    {status.lidarSupported ? <Button title={forceMultiView ? 'Use LiDAR depth' : 'Force multi-view depth (benchmark)'} disabled={recording || status.saving} onPress={() => setForceMultiView(!forceMultiView)} /> : null}
    <Button title="Restart surface detection" disabled={recording || status.saving} onPress={() => setResetToken(value => value + 1)} />
    <View style={styles.row}>
      <Button title="Smaller box" disabled={recording} onPress={() => setSize(Math.max(0.25, size - 0.25))} />
      <Text style={styles.copy}>{size.toFixed(2)} m</Text>
      <Button title="Larger box" disabled={recording} onPress={() => setSize(Math.min(3, size + 0.25))} />
    </View>
    <Button title={captureWithoutBox ? 'Require scan box' : 'Skip box — capture images and poses'} disabled={recording} onPress={() => setCaptureWithoutBox(!captureWithoutBox)} />
    <Button title={recording ? 'Stop and save' : 'Start scan'} disabled={!region && !captureWithoutBox && !recording} onPress={() => setRecording(!recording)} />
    <Button title={sharing ? 'Preparing export…' : 'Export last recording'} disabled={!path || recording || sharing} onPress={async () => {
      if (!path) return;
      setSharing(true);
      try { await capture.shareRecording(path); }
      catch (error) { setStatus({ message: String(error) }); }
      finally { setSharing(false); }
    }} />
    <Text style={styles.copy}>Maximum 120 seconds / 240 frames. RGB, poses and a fused point cloud (points.ply). Exports stay on this phone until you share them.</Text>
    </> : null}
    </ScrollView>
    {mode === 'demo' ? <View style={styles.actionDock}>
      <View style={{ flex: 1 }}><Button primary title="Finish scan" disabled={status.demo?.stage !== 'capturing' || (status.demo?.views ?? 0) < 6} onPress={() => capture.demoFinish()} /></View>
      <View style={{ flex: 1 }}><Button title="Restart" disabled={!status.demo || (status.demo.stage === 'idle' && !status.demo.tableSet)} onPress={() => capture.demoReset()} /></View>
    </View> : null}
  </SafeAreaView>;
}

// The user's fix for an item (index) or the dish (null); label null removes the item.
const correct = (index: number | null, label: string | null) => {
  capture.demoCorrect(index, label).catch(error => Alert.alert('Could not save', String(error)));
};

// "≈ 9 × 6 cm · 41 cm² · 3.2 cm high · ≈ 240 g". Grams only for whole pieces of protein
// (WholePieceDensity); volume needs LiDAR. Without LiDAR there is no height and tall items read large.
const sizeText = (item: FoodItem) => {
  const parts = [`≈ ${item.lengthCm!.toFixed(0)} × ${item.widthCm!.toFixed(0)} cm`, `${item.areaCm2!.toFixed(0)} cm²`];
  if (item.heightCm != null) parts.push(`${item.heightCm.toFixed(1)} cm high`);
  if (item.grams != null) parts.push(`≈ ${Math.round(item.grams / 5) * 5} g`);
  else if (item.volumeCm3 != null) parts.push(`${Math.round(item.volumeCm3)} mL`);
  return parts.join(' · ');
};

// Alternative names, Other… (typed) and, for items, Not food.
function Chips({ options, onPick, onRemove }: { options: string[]; onPick: (label: string) => void; onRemove?: () => void }) {
  const other = () => Alert.prompt('What is it?', 'Name the food as you would on a menu.', text => { if (text?.trim()) onPick(text.trim().toLowerCase()); });
  return <View style={styles.chips}>
    {options.map(o => <Pressable key={o} accessibilityRole="button" onPress={() => onPick(o)} style={styles.chip}><Text style={styles.chipText}>{o}</Text></Pressable>)}
    <Pressable accessibilityRole="button" onPress={other} style={styles.chip}><Text style={styles.chipText}>Other…</Text></Pressable>
    {onRemove ? <Pressable accessibilityRole="button" onPress={onRemove} style={styles.chip}><Text style={styles.chipText}>Not food</Text></Pressable> : null}
  </View>;
}

// Errors arrive in the status as food.error; the ring spots are probed instead.
const identifyThenProbe = (source: FoodSource) => { capture.demoIdentify(source).catch(() => {}).then(() => capture.demoProbe()); };

function DemoPanel({ demo, lidar }: { demo?: Demo; lidar: boolean }) {
  const [approved, setApproved] = useState(false);
  const [details, setDetails] = useState(false);
  const source: FoodSource = 'on-device';
  const fitted = demo?.stage === 'done' && !!demo.rim && !demo.fitting && !!demo.fitReady;
  const ready = fitted && !!demo?.hasPhoto;
  useEffect(() => { if (demo?.stage !== 'done') setApproved(false); }, [demo?.stage]);
  if (!demo) return null;
  const rim = demo.rim;
  const food = demo.food;
  return <View>
    {demo.stage === 'idle' && demo.tableSet ? <View style={styles.row}>
      <Button title="Surface down 5 mm" onPress={() => capture.demoAdjustTable(-5)} />
      <Button title="Surface up 5 mm" onPress={() => capture.demoAdjustTable(5)} />
    </View> : null}
    {demo.stage !== 'idle' ? <View style={styles.coverageCard}>
      <View style={styles.row}><Text style={styles.eyebrow}>COVERAGE</Text><Text style={styles.coverageNumber}>{Math.round(demo.coverage * 100)}%</Text></View>
      <View style={styles.track}><View style={[styles.fill, { width: `${Math.min(100, Math.max(0, demo.coverage * 100))}%` }]} /></View>
      {[1, 0].map(band => <View key={band} style={styles.cellRow} accessibilityLabel={`${band === 1 ? 'High' : 'Lower'} coverage: ${demo.coveredCellsByBand?.[band] ?? 0} of 12 viewpoints`}><Text style={styles.cellLabel}>{band === 1 ? 'HIGH' : 'LOWER'}</Text>{Array.from({ length: 12 }, (_, cell) => <View key={cell} style={[styles.cell, demo.coverageCells?.[band]?.[cell] && styles.cellCovered]} />)}</View>)}
      <View style={styles.row}><Text style={styles.small}>HIGH VIEWS  {demo.coveredCellsByBand?.[1] ?? 0}/12</Text><Text style={styles.small}>LOWER VIEWS  {demo.coveredCellsByBand?.[0] ?? 0}/12</Text></View>
    </View> : null}
    {ready && !approved ? <Button primary title="Use this plate & identify food" onPress={() => { setApproved(true); identifyThenProbe(source); }} /> : null}
    <Pressable accessibilityRole="button" accessibilityState={{ expanded: details }} onPress={() => setDetails(!details)} style={{ paddingVertical: 12 }}><Text style={styles.small}>{details ? 'HIDE SCAN DETAILS' : 'SHOW SCAN DETAILS'}</Text></Pressable>
    {details ? <View>
    {demo.cameraOnly ? <Text style={styles.small}>DEBUG: fitting without LiDAR; the LiDAR check below uses LiDAR's own surface.</Text> : null}
    {demo.tableSet ? <Text style={styles.small}>Surface adjustment: {Math.round(demo.tableOffsetMm ?? 0)} mm{demo.tableCheckMm != null ? ` · photo table check moved it ${demo.tableCheckMm >= 0 ? '+' : ''}${demo.tableCheckMm.toFixed(1)} mm` : demo.cameraOnly && demo.stage === 'done' && !demo.fitting ? ' · photo table check: not enough table in view' : ''}</Text> : null}
    {!lidar && demo.tableSet ? <Text style={styles.small}>Point heights are estimated from the table and plate geometry, not measured food height.</Text> : null}
    <Text style={styles.small}>Last skipped view: {demo.hint ?? 'none'}{demo.rejections ? ` / ${Object.entries(demo.rejections).map(([reason, count]) => `${reason}: ${count}`).join(', ')}` : ''}</Text>
    {demo.stage !== 'idle' ? <Text style={styles.copy}>
      {demo.views} views · {Math.round(demo.coverage * 100)}% coverage{demo.taps > 1 ? ` · ${demo.taps} taps` : ''}{demo.fitting ? ' · fitting…' : ''}
    </Text> : null}
    {rim ? <Text style={styles.copy}>{rim.lengthMm && rim.widthMm ? `Rim ${rim.lengthMm.toFixed(0)} × ${rim.widthMm.toFixed(0)} mm` : `Rim Ø ${rim.diameterMm.toFixed(0)} mm`} · {rim.heightMm.toFixed(0)} mm high{food?.items.length ? '' : ` · ${demo.spots} probe spots 1 in inside`}</Text> : null}
    {demo.lidar && rim ? <Text style={styles.copy}>LiDAR check: Ø {demo.lidar.diameterMm.toFixed(0)} mm ({(rim.diameterMm - demo.lidar.diameterMm >= 0 ? '+' : '')}{(rim.diameterMm - demo.lidar.diameterMm).toFixed(0)} mm) · {demo.lidar.heightMm.toFixed(0)} mm high</Text>
      : demo.stage === 'done' && lidar && rim ? <Text style={styles.copy}>LiDAR check unavailable for this plate.</Text> : null}
    </View> : null}
    {demo.photo && (demo.photo.dim || demo.photo.blurry) && food?.phase !== 'working' ? <Text style={styles.small}>
      {demo.photo.dim && demo.photo.blurry ? 'The food photo is dim and blurry' : demo.photo.dim ? 'The food photo is dim' : 'The food photo is blurry'}, so food names will be less reliable. More light, or holding still over the plate for a moment, helps.
    </Text> : null}
    {food?.phase === 'working' ? <Text style={styles.copy}>Identifying the food{food.source === 'claude' ? ' with Claude' : ' on the phone'}…</Text> : null}
    {food?.phase === 'done' && food.dish ? <View>
      <Text style={styles.copy}>{food.dish.corrected ? `Dish: ${food.dish.label} (your correction)` : `Looks like ${food.dish.label} (${Math.round(food.dish.confidence * 100)}%)`}</Text>
      <Chips options={food.dish.alternatives} onPick={label => correct(null, label)} />
    </View> : null}
    {details && food?.phase === 'done' && food.model ? <Text style={styles.small}>{food.model}{food.saved ? ` · saved scan ${food.saved}` : ''}</Text> : null}
    {food?.phase === 'failed' ? <Text style={styles.error}>{food.error}</Text> : null}
    {food?.phase === 'done' && food.items.some(item => item.per100g) ? <View style={styles.notice}>
      <Text style={styles.noticeTitle}>Nutrition per 100 g</Text>
      <Text style={styles.copy}>We don't know yet exactly how many grams are on the plate, so we can't give the calories for the whole dish. Each food shows what 100 g of it contains. Once you've eaten, the scale weighs what's left and you get the actual amount you ate.</Text>
    </View> : null}
    {food?.phase === 'done' && food.items.length ? <Text style={styles.small}>Wrong? Tap the right name, or Other… to type it. Your fixes are saved with the scan.</Text> : null}
    {food?.items.map((item, i) => <View key={`${i}-${item.label}`} style={styles.itemRow}>
      <View style={[styles.legend, { borderBottomWidth: 0 }]}>
        <View style={[styles.swatch, { backgroundColor: item.color }]} />
        <Text style={styles.copy}>{item.label}{item.corrected ? ' (your correction)' : ` · ${item.category}${item.confidence < 0.6 ? ` · unsure (${Math.round(item.confidence * 100)}%)` : ''}`}</Text>
      </View>
      {item.per100g ? <Text style={styles.copy}>{item.per100g.text}{item.per100g.proxy ? ' (closest match)' : ''}</Text> : null}
      {item.areaCm2 != null ? <Text style={styles.small}>{sizeText(item)}</Text> : null}
      {item.maybeBarePlate && !item.corrected ? <Text style={styles.small}>This may be bare plate. Tap Not food if nothing is there.</Text> : null}
      {item.corrected ? null : <Chips options={item.alternatives ?? []} onPick={label => correct(i, label)} onRemove={() => correct(i, null)} />}
    </View>)}
    {ready && approved && food?.phase !== 'working' ? <Button title={food?.items.length ? 'Identify again' : 'Identify food'} onPress={() => identifyThenProbe(source)} /> : null}
    {food?.savedCount ? <Button title={`Share food scans (${food.savedCount})`} onPress={() => capture.shareFoodScans().catch(error => Alert.alert('Could not share', String(error)))} /> : null}
    {demo.probe?.running ? <Text style={styles.copy}>Probing {Math.min(demo.probe.done + 1, demo.probe.total)} of {demo.probe.total}…</Text>
      : fitted && approved && food?.phase !== 'working' ? <Button title={demo.probe?.done ? 'Probe again' : 'Simulate probing'} onPress={() => capture.demoProbe()} /> : null}
    {food?.phase === 'done' && demo.meal ? <MealPanel meal={demo.meal} probing={!!demo.probe?.running} /> : null}
    {demo.spots > 0 ? <View style={styles.row}>
      <Button title="Points down 2 mm" onPress={() => capture.demoNudge(-2)} />
      <Text style={styles.copy}>{(demo.heightOffsetMm ?? 0) >= 0 ? '+' : ''}{(demo.heightOffsetMm ?? 0).toFixed(0)} mm</Text>
      <Button title="Up 2 mm" onPress={() => capture.demoNudge(2)} />
    </View> : null}
  </View>;
}
const g = (grams: number) => `${Math.round(grams)} g`;
const kcal = (lo: number, hi: number) => Math.round(lo) === Math.round(hi) ? `${Math.round(lo)} kcal` : `${Math.round(lo)}–${Math.round(hi)} kcal`;
const leftText = (fraction: number) => fraction < 0.03 ? 'all of it' : fraction > 0.97 ? 'none of it' : `about ${Math.round((1 - fraction) * 100)}%`;

// The meal after the scan: starting weight, eating, All done, a photo of what's left, the intake.
function MealPanel({ meal, probing }: { meal: Meal; probing: boolean }) {
  const scale = meal.scale;
  const act = (f: () => Promise<void>) => () => { f().catch(error => Alert.alert('Something went wrong', String(error))); };
  const r = meal.result;
  return <View style={styles.mealCard}>
    <View style={styles.row}>
      <Text style={styles.eyebrow}>MEAL</Text>
      {scale ? <Text style={styles.small}>{scale.simulated ? 'SIMULATED SCALE' : scale.name.toUpperCase()} · {scale.grams != null ? g(scale.grams) : '—'}</Text> : null}
    </View>
    {meal.scanSpreadG > 10 ? <Text style={styles.error}>The scale reading moved by {g(meal.scanSpreadG)} during the scan. Make sure nothing but the plate is on the scale.</Text> : null}
    {meal.phase === 'off' && !probing ? <>
      <Text style={styles.copy}>Probe the food, or start the meal now. The plate is weighed once nothing is touching it.</Text>
      <Button primary title="Start meal" onPress={act(capture.mealStart)} />
    </> : null}
    {meal.phase === 'waitingStart' ? <Text style={styles.copy}>Weighing the plate… keep hands and utensils off it for a moment.</Text> : null}
    {meal.startG != null && meal.phase !== 'done' ? <Text style={styles.small}>Start: {g(meal.startG)} on the scale (plate and food){meal.addedG > 0 ? ` · ${g(meal.addedG)} added since` : ''}</Text> : null}
    {meal.phase === 'eating' ? <>
      {meal.suggestDone ? <Text style={styles.copy}>Nothing has changed for a while. Finished?</Text> : null}
      <Button primary title="All done" onPress={act(capture.mealDone)} />
    </> : null}
    {meal.phase === 'endPhoto' ? <>
      <Text style={styles.copy}>{meal.lifted ? 'The plate came off the scale, so its finishing weight is saved. If anything was left, put it back and take a photo.' : 'Hold the phone over the plate so all of it is in view.'}</Text>
      {meal.error ? <Text style={styles.error}>{meal.error}</Text> : null}
      <View style={styles.row}>
        <View style={{ flex: 1 }}><Button primary title="Take photo" onPress={act(capture.mealPhoto)} /></View>
        <View style={{ flex: 1 }}><Button title="Plate was clean" onPress={act(capture.mealClean)} /></View>
      </View>
    </> : null}
    {meal.phase === 'measuring' ? <Text style={styles.copy}>Measuring what's left…</Text> : null}
    {r ? <View>
      <Text style={styles.resultHeadline}>{kcal(r.kcalLow, r.kcalHigh)}</Text>
      <Text style={styles.copy}>You ate {g(r.eatenG)}: {g(r.fatG)} fat, {g(r.proteinG)} protein, {g(r.carbsG)} carbs.</Text>
      {r.items.map((item, i) => <Text key={`${i}-${item.label}`} style={styles.small}>{item.label}: {g(item.eatenG)} ({leftText(item.fractionLeft)}){item.kcalLow != null ? ` · ${kcal(item.kcalLow, item.kcalHigh!)}` : ' · no nutrition data'}</Text>)}
      <Text style={styles.small}>Grams come from the scale. Calories are a range because what's in each food comes from a food database until the probe measures it.{r.unknownG > 0 ? ` ${g(r.unknownG)} is food we have no data for.` : ''}{scale?.simulated ? ' This meal used the simulated scale, so its weights are made up from the camera.' : ''}</Text>
    </View> : null}
    {scale?.simulated && (meal.phase === 'eating' || meal.phase === 'endPhoto') ? <View style={styles.simBox}>
      <Text style={styles.small}>SIMULATE THE SCALE</Text>
      <View style={styles.chips}>
        {meal.phase === 'eating' ? <>
          <Pressable accessibilityRole="button" onPress={act(() => capture.simScale('bite'))} style={styles.chip}><Text style={styles.chipText}>Take a bite</Text></Pressable>
          <Pressable accessibilityRole="button" onPress={act(() => capture.simScale('add'))} style={styles.chip}><Text style={styles.chipText}>Add 50 g</Text></Pressable>
          <Pressable accessibilityRole="button" onPress={act(() => capture.simScale('lift'))} style={styles.chip}><Text style={styles.chipText}>Lift plate</Text></Pressable>
        </> : <Pressable accessibilityRole="button" onPress={act(() => capture.simScale('putBack'))} style={styles.chip}><Text style={styles.chipText}>Put plate back</Text></Pressable>}
      </View>
    </View> : null}
    {meal.events.filter(e => e.type === 'added').map((e, i) => <Text key={i} style={styles.small}>Food added: {g(e.grams ?? 0)}</Text>)}
  </View>;
}

const styles = StyleSheet.create({
  page: { flex: 1, backgroundColor: brand.background },
  loading: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  topLine: { height: 2, backgroundColor: brand.accent },
  header: { paddingHorizontal: 20, paddingVertical: 6 },
  headerRow: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 10 },
  logoBlock: { width: 100, gap: 6 },
  buildLabel: { fontFamily: brand.mono, fontSize: 8, letterSpacing: 1, color: brand.muted },
  eyebrow: { fontFamily: brand.mono, fontSize: 10, letterSpacing: 1, color: brand.body },
  tabs: { flex: 1, maxWidth: 245, flexDirection: 'row', borderBottomWidth: 1, borderColor: brand.line },
  tab: { flex: 1, minWidth: 0, minHeight: 44, paddingHorizontal: 5, alignItems: 'center', justifyContent: 'center', borderBottomWidth: 2, borderColor: 'transparent' },
  activeTab: { borderColor: brand.accent },
  tabLabel: { fontFamily: brand.sans, fontSize: 11, lineHeight: 14, textAlign: 'center', color: brand.muted },
  activeTabLabel: { color: brand.ink },
  cameraFrame: { flex: 1, minHeight: 220, marginHorizontal: 20, marginTop: 4, backgroundColor: brand.ink, overflow: 'hidden' },
  camera: { flex: 1 },
  cameraTag: { position: 'absolute', top: 12, left: 12, flexDirection: 'row', alignItems: 'center', gap: 7, padding: 8, backgroundColor: '#1A1A18CC' },
  liveDot: { width: 5, height: 5, backgroundColor: brand.accent },
  cameraTagText: { fontFamily: brand.mono, fontSize: 9, letterSpacing: 0.8, color: '#F1F0ED' },
  actionDock: { flexDirection: 'row', gap: 10, paddingHorizontal: 20, paddingVertical: 8, borderTopWidth: 1, borderColor: brand.line },
  controls: { flex: 1 }, controlsContent: { padding: 20, paddingBottom: 32 },
  copy: { paddingVertical: 6, color: brand.body, fontFamily: brand.sans, fontSize: 14, lineHeight: 20, flexShrink: 1 },
  small: { paddingVertical: 5, color: brand.muted, fontFamily: brand.mono, fontSize: 10, lineHeight: 16, flexShrink: 1 },
  error: { paddingVertical: 8, color: brand.danger, fontFamily: brand.sans, fontSize: 14, lineHeight: 20 },
  legend: { flexDirection: 'row', alignItems: 'center', gap: 8, borderBottomWidth: 1, borderColor: brand.line },
  swatch: { width: 7, height: 7 },
  notice: { marginVertical: 8, padding: 12, borderLeftWidth: 2, borderColor: brand.accent, backgroundColor: brand.panel },
  mealCard: { marginVertical: 10, paddingVertical: 12, borderTopWidth: 1, borderBottomWidth: 1, borderColor: brand.line },
  resultHeadline: { paddingTop: 6, fontFamily: brand.sans, fontSize: 30, lineHeight: 36, color: brand.ink },
  simBox: { marginTop: 10, padding: 10, borderWidth: 1, borderStyle: 'dashed', borderColor: brand.line },
  noticeTitle: { fontFamily: brand.sans, fontSize: 15, color: brand.ink },
  itemRow: { paddingBottom: 6, borderBottomWidth: 1, borderColor: brand.line },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 6, paddingVertical: 4 },
  chip: { minHeight: 32, paddingHorizontal: 10, justifyContent: 'center', borderWidth: 1, borderColor: brand.line, backgroundColor: brand.panel },
  chipText: { fontFamily: brand.sans, fontSize: 13, color: brand.ink },
  headline: { paddingVertical: 8, fontSize: 18, lineHeight: 25, fontFamily: brand.sans, color: brand.ink },
  row: { flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 },
  coverageCard: { borderTopWidth: 1, borderBottomWidth: 1, borderColor: brand.line, paddingVertical: 12, marginVertical: 8 },
  cellRow: { flexDirection: 'row', gap: 4, alignItems: 'center', marginVertical: 4 },
  cellLabel: { width: 42, fontFamily: brand.mono, fontSize: 9, color: brand.muted },
  cell: { flex: 1, height: 8, backgroundColor: brand.line },
  cellCovered: { backgroundColor: brand.accent },
  coverageNumber: { fontFamily: brand.mono, fontSize: 25, color: brand.ink },
  track: { height: 3, backgroundColor: brand.line, marginVertical: 12 },
  fill: { height: 3, backgroundColor: brand.accent },
});
