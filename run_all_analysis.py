"""Batch entry point used for the full Fly Analysis run."""
from pathlib import Path
from datetime import datetime
import re
import analyse_movement as a


def run():
    root = next(p for p in Path.cwd().glob('Fly_Analysis*') if p.is_dir())
    output = root.parent / ('results_all_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    source = Path(a.__file__).read_text(encoding='utf-8')
    original_parse = a.parse_name

    def parse_batch_name(path, default_sex=None, default_day=None):
        # Folder names supply metadata that some older filenames omit.
        folder = re.fullmatch(r'([mf])_(\d+)d', path.parent.name, re.IGNORECASE)
        sex = folder[1].lower() if folder else None
        day = int(folder[2]) if folder else None
        display_path = path.with_name(path.name.replace(' (error)_Tracks', '_Tracks'))
        try:
            meta = original_parse(display_path, sex, day)
        except ValueError as exc:
            if folder or not str(exc).startswith('Unrecognised filename:'):
                raise
            raise ValueError(
                f'{path.name}: cannot identify the recording from its filename. '
                'Include the sex and age in the filename, or put it in a folder '
                'such as f_20d or m_10d.'
            ) from exc
        if display_path != path:
            meta['name_parse_note'] = 'Source filename marked (error); included after XML extraction'
        return meta

    main_source = source[source.index('def main(argv=None):'):source.index("if __name__=='__main__':")]
    main_source = main_source.replace('args.input.iterdir()', "args.input.rglob('*.xml')")
    main_source = main_source.replace(
        'meta=parse_name(path, fallback_sex, fallback_day)', 'meta=parse_batch_name(path)'
    )
    a.parse_batch_name = parse_batch_name
    exec(compile(main_source, a.__file__, 'exec'), vars(a))
    print(f'Output: {output}', flush=True)
    a.main([str(root), '--output', str(output), '--fps', '6', '--override-unit-labels'])


if __name__ == '__main__':
    run()
