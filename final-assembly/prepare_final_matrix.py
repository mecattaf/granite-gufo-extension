"""Prepare source identities and argv only; starts no process/model or benchmark."""
import hashlib
import json
from pathlib import Path
R = Path('/tmp/gufo-ibm-benchmark-run')
L = Path('/tmp/gufo-loom-comparison-evidence')
S = Path('/tmp/gufo-ibm-extensions')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def write(path, data): Path(path).write_text(json.dumps(data, indent=2) + '\n')
F = R / 'source-fingerprints'; F.mkdir(exist_ok=True)
build_path = Path('/tmp/gufo-ibm-source-final-builds/build.json');build = load(build_path)
width8_path = Path('/tmp/gufo-ibm-optimized-width8-evidence/build.json'); width8 = load(width8_path)
corpora = load(R / 'corpus-identities.json')
identities = load(L / 'runtime-identities.json')
common = {'schema': 'granite.benchmark-source-fingerprint.v1', 'scope': 'Pinned source/runtime identities only; execution must add fresh exclusive-GPU, host/power and quiescent-build evidence',
          'gufo': {'version': '0.39.0', 'revision': build['host_revision'], 'api': build['extension_api'], 'sdk_build_id': build['sdk_build_id'], 'binary': identities['gufo']['binary'], 'binary_sha256': identities['gufo']['sha256']},
          'measurement_helpers': {'serving_bench.py': '6e85eec69a7aa6852472a79f7ddad0ae7505171a47fbbe0bc6518e31294db623', 'servers.py': '29f08c51bd4d5324aed59efe86a6f2c267285d9fc61c61c6214b6f2d0890ee22', 'llm.py': 'a18ea7fddff9ba356ff6a2c97dc99c765b1906357e8d50b4c501683ea86b1ecc', 'benchmark_pages.py': sha(S/'tools/benchmark_pages.py')},
          'corpora': corpora, 'request_max_tokens': 16384, 'temperature': 0, 'cache_prompt': False}
models = {'docling': '1a542535d21bf6cc423f9b0fa96e94641b65217a', 'vision': '3f336654d2c97e104c69039dbaa86aad50754069'}
fp = {}
for label, variant in [('baseline', build['variants']['baseline']), ('combined4', build['variants']['combined']), ('width8', width8)]:
    is8 = label == 'width8'; proof = width8_path if is8 else build_path
    data = common | {'candidate': 'native-' + label, 'precision': 'BF16', 'model_revisions': models,
                     'source_manifest': {'path': str(proof), 'sha256': sha(proof), 'production_source_sha256': variant.get('production_source_manifest_sha256'), 'full_snapshot_manifest_sha256': variant['full_snapshot_manifest_sha256']},
                     'module_root': variant['module_root'], 'module_sha256': variant['module_sha256'],
                     'native_dependency_closure': build['dependencies'], 'build_profile': build['profile'],
                     'maximum_AR_physical_width': 1 if label == 'baseline' else 8 if is8 else 4,
                     'MTP_physical_width': 'record observed plan; AR width is not an MTP width claim',
                     'acceptance': 'production baseline' if label == 'baseline' else 'candidate correctness only; performance acceptance pending'}
    if is8:
        data['source_manifest']['production_source_file_map_sha256'] = hashlib.sha256(json.dumps(variant['production_source_sha256'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        data['correctness_gate'] = 'separate width8 gate proof required before timing; running at preparation'
    elif label == 'combined4':
        q = Path('/tmp/gufo-ibm-optimized-evidence/final-source-qualification.json')
        data['correctness_gate'] = {'path': str(q), 'sha256': sha(q), 'status': 'pass', 'planned_gates': 13}
    target = F / ('native-' + label + '.json');write(target, data);fp['native-' + label] = target
package = load(L/'package-v0.2.0.json')
weights = package['weights']
for runtime in ['standalone-loom-0.2', 'standalone-loom-0.3', 'gufo-loom-0.2']:
    is3 = runtime.endswith('0.3'); isgufo = runtime.startswith('gufo')
    version = '0.3' if is3 else '0.2'; r = identities['gufo' if isgufo else 'loom-' + version]
    deploy = L / ('loom-' + version + '-cache-off.deployment.json')
    data = common | {'candidate': runtime, 'precision': 'Q4_K_M/F16', 'model_revision': models['vision'],
                     'runtime_binary': {k:r[k] for k in ['binary', 'sha256']},
                     'runtime_source_revision': '0cd370f2baaa0cfef47cc23007f1a109906f8a52' if isgufo else 'e2c41a720363911c04606ce0f4417e2d55630352' if is3 else None,
                     'runtime_source_attestation': 'known embedded source pin' if isgufo else 'runtime version banner' if is3 else 'published wheel SHA only; binary says unknown commit',
                     'package_revision': '83ee802d8f43ee5babdaed291d6781d9cc3babe1' if is3 else package['source_revision'],
                     'weights': weights, 'deployment': {'path': str(deploy), 'sha256': sha(deploy)},
                     'maximum_physical_rows': 4, 'logical_C8': 'eight HTTP requests queue through four physical rows; not batch8',
                     'request_context_bound': 32768, 'total_context_pool': 131072,
                     'parameter_mode': 'file' if is3 else 'preload', 'pool_backing': 'fixed',
                     'device': 'amdgpu://?completion_spin_ns=4294967295',
                     'token_count_convention': 'Gufo API excludes terminating EOS' if isgufo else 'Standalone API includes terminating EOS',
                     'quality_scope': 'captured C1 cells only; transfer to any timed row only through equal full-output hash'}
    if not isgufo and not is3: data['published_wheel_sha256'] = load(L/'hrx-loom-0.2.0-wheel.json')['digests']['sha256']
    target = F / (runtime + '.json');write(target, data);fp[runtime] = target
for version, path, digest in [('0.2.0', '/nix/store/l25cy8smb85niadsdgj6lpz8s794gjhs-granite-docling-0.2.0/libexec/granite-docling/granite_docling.py', '87d1988d6ffa80dfd654b7d985b138353091697ae197626198fdbbe165eeaafa'), ('0.1.0', '/nix/store/wf3g2x38317cw94sxvd4m6znqyhg0kx1-granite-docling-0.1.0/libexec/granite-docling/granite_docling.py', '70b3a7cdb27200b55c2933cf5d4d7f2855f4241fc75382c607174ccefe3d72ba')]:
    data = common | {'candidate': 'legacy-docling-' + version, 'precision': 'BF16', 'mtp': False, 'model_revision': models['docling'],
                     'legacy_module': {'path': path, 'sha256': digest, 'version': version},
                     'reference_python': {'torch': '2.13.0+rocm10.1.0', 'transformers': '5.23.0', 'tokenizers': '0.23.1', 'reference_python.py_sha256': sha(S/'tools/reference_python.py')},
                     'legacy_benchmark.py_sha256': sha(S/'tools/legacy_benchmark.py'),
                     'width_kind': 'static batch; distinct from HTTP concurrency',
                     'token_count_convention': 'raw generated-ID count includes actual EOS',
                     'timing_scope': 'complete generate_batch call plus image decoding and legacy postprocessing; load and warmup excluded',
                     'memory_scope': 'retained Torch allocator peaks are not device-global HIP memory'}
    target = F / ('legacy-docling-' + version + '.json');write(target, data);fp['legacy-' + version] = target
prefix = ['/home/tom/.local/bin/runtime-test', '--allow-gpu', '/dev/dri/renderD128', '--', 'env', 'PYTHONDONTWRITEBYTECODE=1', 'python3']
entries = []
for model in ['docling', 'vision']:
    for variant in ['baseline', 'combined4', 'width8']:
        for mtp in ([False, True] if model == 'docling' and variant != 'width8' else [False]):
            v = width8 if variant == 'width8' else build['variants']['baseline' if variant == 'baseline' else 'combined']
            for wave, levels, sessions in [('c8-first', '8', 8), ('interactive-and-c4', '1,4', 4)]:
                identifier = model + '-native-' + variant + ('-mtp' if mtp else '-ar')
                argv = prefix + [str(R/'run_native_pages.py'), '--model', model, '--extensions-dir', v['module_root'], '--label', identifier,
                    '--fingerprint', str(fp['native-' + variant]), '--concurrency', levels, '--sessions', str(sessions), '--repetitions', '3', '--warmup', '1',
                    '--out', '/tmp/gufo-ibm-evidence/final-benchmarks/' + wave + '/' + identifier]
                if mtp: argv.append('--mtp')
                entries.append({'id': identifier, 'model': model, 'wave': wave, 'width_kind': 'request concurrency', 'logical_concurrency': levels, 'server_sessions': sessions,
                                'maximum_AR_physical_width': 1 if variant == 'baseline' else 8 if variant == 'width8' else 4,
                                'precision': 'BF16', 'mtp': mtp, 'eligibility': 'width8 proof required' if variant == 'width8' else 'candidate correctness qualified; acceptance requires timings' if variant == 'combined4' else 'baseline control', 'argv': argv})
for runtime, directory in [('standalone-loom-0.3','matched-loom-0.3'), ('standalone-loom-0.2','matched-standalone02'), ('gufo-loom-0.2','matched-gufo02')]:
    for wave, levels in [('c8-first', '8'), ('interactive-and-c4', '1,4')]:
        argv = prefix + [str(L/'run_loom_pages.py'), '--runtime', runtime, '--mode', 'performance', '--fingerprint', str(fp[runtime]), '--quality-reference', '/tmp/gufo-ibm-cell-quality/' + directory + '/report.json',
                         '--concurrency', levels, '--repetitions', '3', '--warmup', '1', '--out', '/tmp/gufo-ibm-evidence/final-benchmarks/' + wave + '/' + runtime]
        entries.append({'id':runtime,'model':'vision','wave':wave,'width_kind':'request concurrency','logical_concurrency':levels,'server_sessions':4,'maximum_physical_rows':4,'precision':'Q4_K_M/F16','mtp':False,'eligibility':'three C1 prerequisite captures pass; new width results qualify their own outputs','argv':argv})
for wave, batch in [('c8-first',8),('interactive-b1',1),('static-b4',4)]:
    argv = prefix + [str(S/'tools/reference_python.py'), str(S/'tools/legacy_benchmark.py'), 'docling', '--model-dir','/var/lib/local-models/granite-docling-v2-2b-bf16', '--legacy-module','/nix/store/l25cy8smb85niadsdgj6lpz8s794gjhs-granite-docling-0.2.0/libexec/granite-docling/granite_docling.py',
                     '--manifest',corpora['docling']['path'],'--fingerprint',str(fp['legacy-0.2.0']),'--batch',str(batch),'--max-tokens','16384','--warmup','1','--repetitions','3','--out','/tmp/gufo-ibm-evidence/final-benchmarks/'+wave+'/legacy-docling-0.2.0-b'+str(batch)+'.json']
    entries.append({'id':'legacy-docling-0.2.0-b'+str(batch),'model':'docling','wave':wave,'width_kind':'static batch','batch':batch,'precision':'BF16','mtp':False,'eligibility':'retained installed native helper; preserve batch-specific fidelity','argv':argv})
for entry in entries:
    index = entry['argv'].index('--fingerprint') + 1
    source_fingerprint = entry['argv'][index]
    qualified_fingerprint = R / 'qualified-fingerprints' / (entry['wave'] + '-' + entry['id'] + '.json')
    entry['source_fingerprint'] = source_fingerprint
    entry['preflight_argv'] = ['python3', str(R/'quiet_fingerprint.py'), '--base', source_fingerprint, '--output', str(qualified_fingerprint)]
    entry['preflight_scope'] = 'host-visible PID namespace, before this one measurement; benchmark child uses runtime-test'
    entry['argv'][index] = str(qualified_fingerprint)
(R/'qualified-fingerprints').mkdir(exist_ok=True)
priority = ['vision-native-width8-ar', 'standalone-loom-0.3', 'docling-native-width8-ar', 'docling-native-combined4-mtp', 'legacy-docling-0.2.0-b8', 'vision-native-combined4-ar', 'vision-native-baseline-ar', 'docling-native-combined4-ar', 'docling-native-baseline-mtp', 'docling-native-baseline-ar', 'gufo-loom-0.2', 'standalone-loom-0.2']
phase1 = sorted([entry for entry in entries if entry['wave'] == 'c8-first'], key=lambda entry: priority.index(entry['id']))
write(R/'phase1-argv.json', {'schema': 'granite.phase1-benchmark-argv.v1', 'status': 'prepared only; root owns GPU lease, eligibility review, preflight then benchmark', 'driver_sha256': {str(R/'run_native_pages.py'):sha(R/'run_native_pages.py'), str(L/'run_loom_pages.py'):sha(L/'run_loom_pages.py')}, 'invocations': phase1})
write(R/'final-benchmark-matrix.json', {'schema':'granite.final-benchmark-matrix.v1','status':'prepared argv/source identities only; no measurements run','priority':'C8/B8 first, then C1 interactive and C4 control; C2 exploratory only if behavior warrants it', 'common':{'requests_per_cycle':8,'warmup_complete_cycles':1,'measured_repetitions':3,'request_max_tokens':16384,'context_tokens_including_output':32768,'cache':'off','decode':'greedy','fresh_preflight_required':True,'native_sessions':'8 in C8 wave;4 in C1/C4 wave; do not compare session reservations as equal memory'}, 'driver_sha256':{str(R/'run_native_pages.py'):sha(R/'run_native_pages.py'),str(L/'run_loom_pages.py'):sha(L/'run_loom_pages.py')},'source_fingerprints':{k:{'path':str(v),'sha256':sha(v)} for k,v in fp.items()},'invocations':entries})
print('Prepared',len(fp),'minimal source fingerprints and',len(entries),'explicit run invocations; no launch')
