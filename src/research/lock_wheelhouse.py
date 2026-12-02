"""Create a Windows Python 3.13 wheel hash lock from a resolved wheelhouse."""
import hashlib
from pathlib import Path
from packaging.utils import parse_wheel_filename

def build(directory):
 entries={}
 for path in sorted(Path(directory).glob('*.whl')):
  name,version,_,_=parse_wheel_filename(path.name)
  if name in entries: raise ValueError(f'Duplicate distribution: {name}')
  entries[name]=f'{name}=={version} --hash=sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}'
 if not entries: raise ValueError('No wheels found')
 return '# Windows x86-64 / CPython 3.13; generated from resolved wheelhouse\n'+'\n'.join(entries.values())+'\n'

if __name__=='__main__':
 Path('requirements_offline_win_py313.lock').write_text(build('wheelhouse'),encoding='utf-8')
