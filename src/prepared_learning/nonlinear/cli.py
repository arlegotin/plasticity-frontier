"""Machine-readable, lazy-dispatched nonlinear study commands."""
import argparse
import json
from pathlib import Path
import sqlite3

from .config import load_config


COMMANDS = ('doctor', 'validate-config', 'check-mechanism', 'smoke', 'calibrate-runtime', 'tune', 'pilot', 'plan', 'freeze', 'confirm', 'analyze', 'report', 'verify', 'replay')


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None):
    try:
        parser = JsonArgumentParser(prog='prepared_learning.nonlinear')
        parser.add_argument('command', choices=COMMANDS)
        parser.add_argument('--config', type=Path)
        parser.add_argument('--output', type=Path)
        parser.add_argument('--selection', type=Path)
        parser.add_argument('--calibration', type=Path)
        parser.add_argument('--pilot', type=Path)
        parser.add_argument('--confirmation-output', type=Path)
        parser.add_argument('--design', type=Path)
        parser.add_argument('--manifest', type=Path)
        parser.add_argument('--evidence', type=Path)
        parser.add_argument('--run', type=Path)
        parser.add_argument('--resume', action='store_true')
        parser.add_argument('--mode', choices=('arithmetic', 'checkpoint', 'retrain'))
        parser.add_argument('--scope', choices=('subset', 'full'))
        args = parser.parse_args(argv)
        if args.command == 'validate-config':
            if args.config is None:
                raise ValueError('--config is required')
            config = load_config(args.config)
            result = {'status': 'valid', 'config': config.as_dict(), 'inner_scalar_count': config.inner_scalar_count, 'unique_source_labels': config.unique_source_labels}
        elif args.command == 'doctor':
            if args.output is None:
                raise ValueError('--output is required')
            from .runtime import doctor
            from .store import read_json
            artifact = doctor(args.output)
            result = read_json(args.output/artifact.path)
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0 if result['status'] == 'ok' else 2
        elif args.command == 'tune':
            if args.config is None or args.output is None:
                raise ValueError('--config and --output are required')
            from .tuning import tune
            selection = tune(load_config(args.config), args.output, calibration=args.calibration, resume=args.resume)
            result = {'status': selection.payload['status'], 'code': selection.payload['code'], 'confirmatory': False, 'artifact_path': str(selection.path), 'selection_hash': selection.payload['selection_hash']}
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0 if result['status'] == 'resolved' else 2
        elif args.command == 'pilot':
            if args.selection is None or args.output is None:
                raise ValueError('--selection and --output are required')
            from .tuning import load_selection
            from .planning import run_pilot
            pilot = run_pilot(load_selection(args.selection), args.output, resume=args.resume)
            result = {'status': pilot.payload['status'], 'confirmatory': False, 'artifact_path': str(pilot.path), 'pilot_hash': pilot.payload['pilot_hash']}
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0 if result['status'] == 'valid' else 2
        elif args.command == 'plan':
            if args.pilot is None or args.output is None:
                raise ValueError('--pilot and --output are required')
            from .planning import load_pilot, write_planned_design
            design = write_planned_design(load_pilot(args.pilot), args.output, confirmation_output=args.confirmation_output)
            result = {'status': design.payload['status'], 'artifact_path': str(design.path), 'design_hash': design.payload['design_hash'], 'J': design.payload['J'], 'T': design.payload['T']}
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0 if result['status'] == 'PLANNED' else 2
        elif args.command == 'freeze':
            if args.design is None or args.evidence is None or args.output is None:
                raise ValueError('--design, --evidence and --output are required')
            from .planning import Design
            from .protocol import freeze, load_gate_evidence
            from .store import read_json
            manifest = freeze(Design(read_json(args.design), args.design), load_gate_evidence(args.evidence), args.output)
            result = {'status': 'frozen', 'artifact_path': str(manifest.path), 'protocol_hash': manifest.payload['protocol_hash'], 'scientific_source_commit': manifest.payload['source_commit']}
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0
        elif args.command == 'confirm':
            if args.manifest is None or args.output is None:
                raise ValueError('--manifest and --output are required for frozen confirmation')
            from .protocol import load_frozen
            from .execution import confirm
            from .store import read_json
            artifact = confirm(load_frozen(args.manifest), args.output, args.resume)
            payload = read_json(args.output/artifact.path)
            result = {'status': payload['status'], 'confirmatory': True, 'artifact_path': str((args.output/artifact.path).resolve()), 'sha256': artifact.sha256, 'health': payload['health']}
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0 if result['status'] == 'completed' else 2
        elif args.command == 'analyze':
            if args.manifest is None or args.run is None:
                raise ValueError('--manifest and --run are required for frozen analysis')
            from .protocol import load_frozen
            from .analysis import analyze_run
            analysis = analyze_run(load_frozen(args.manifest), args.run).as_dict()
            result = {'status': analysis['status'], 'verdict': analysis['verdict'], 'statistical_verdict': analysis['statistical_verdict'], 'precision_status': analysis['precision_status'], 'artifact_path': str((args.run/'analysis.json').resolve())}
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0 if analysis['status']=='complete' else 2
        elif args.command == 'verify':
            if args.run is None:
                raise ValueError('--run is required')
            import importlib.util
            import sysconfig
            candidates = (Path(__file__).resolve().parents[3]/'scripts/verify_nonlinear_results.py', Path(sysconfig.get_path('data'))/'share/plasticity-frontier/scripts/verify_nonlinear_results.py')
            script = next((path for path in candidates if path.is_file()),None)
            if script is None:
                raise ValueError('installed independent verifier is unavailable')
            spec = importlib.util.spec_from_file_location('_nonlinear_independent_verifier',script)
            verifier = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(verifier)
            result = verifier.verify_bundle(args.run)
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0 if result['analysis']['status']=='complete' else 2
        elif args.command == 'report':
            if args.run is None or args.output is None:
                raise ValueError('--run and --output are required')
            from .reporting import report
            from .store import read_json
            artifact = report(args.run,args.output)
            payload = read_json(args.output/artifact.path)
            result = {'status':payload['status'],'verdict':payload['verdict'],'precision_status':payload['precision_status'],'artifact_path':str((args.output/artifact.path).resolve()),'sha256':artifact.sha256}
            print(json.dumps(result,sort_keys=True,allow_nan=False))
            return 0 if payload['status']=='complete' else 2
        elif args.command == 'replay':
            if args.run is None or args.output is None or args.mode is None:
                raise ValueError('--run, --mode and --output are required')
            from .replay import replay
            result = replay(args.run,args.mode,args.scope or 'subset',args.output,resume=args.resume).as_dict()
            print(json.dumps(result,sort_keys=True,allow_nan=False))
            return 0 if result['status']=='matched' else 2
        elif args.command in ('smoke', 'calibrate-runtime', 'check-mechanism'):
            if args.output is None:
                raise ValueError('--output is required')
            if args.command == 'check-mechanism':
                from .diagnostics import mechanism_report
                artifact = mechanism_report(args.output)
            else:
                if args.config is None:
                    raise ValueError('--config is required')
                from .tuning import calibrate_runtime, run_smoke
                run_stage = run_smoke if args.command == 'smoke' else calibrate_runtime
                artifact = run_stage(load_config(args.config), args.output)
            from .store import read_json
            payload = read_json(args.output/artifact.path)
            result = {'status': payload['status'], 'confirmatory': False, 'artifact_path': str((args.output/artifact.path).resolve()), 'sha256': artifact.sha256}
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0 if result['status'] == 'completed' else 2
        else:
            raise ValueError(f'{args.command}: required stage implementation or inputs are unavailable')
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError, ArithmeticError, sqlite3.Error) as exc:
        from .runtime import is_resource_interruption
        code = 'LOCAL_RESOURCE_LIMIT' if is_resource_interruption(exc) else 'DEPENDENCY_UNAVAILABLE' if isinstance(exc, ImportError) else 'NUMERICAL_UNRESOLVED' if isinstance(exc, (RuntimeError, ArithmeticError)) else 'INVALID_REQUIREMENTS'
        print(json.dumps({'status': 'error', 'code': code, 'message': str(exc)}, sort_keys=True, allow_nan=False))
        return 2
