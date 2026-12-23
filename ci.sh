#!/bin/bash

set -Eeuxo pipefail # https://vaneyckt.io/posts/safer_bash_scripts_with_set_euxo_pipefail/
IFS=$'\n\t'

THISDIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"

if [[ -n ${GITHUB_ACTIONS-} ]];
# The '-' hyphen above tests without angering the 'set -u' about unbound variables
then
  echo "C.I. environment was detected."

  # Try various ways to print OS version info.
  # This lets us keep a record of this in our CI logs,
  # in case the CI docker images change.
  uname -a       || true
  lsb_release -a || true
  gcc --version  || true  # oddly, gcc often prints great OS information
  cat /etc/issue || true

  # What environment variables did the C.I. system set? Print them:
  env

  pip3 install -r ./requirements.txt

  #./ci/linux_apt_get_deps.sh

else
  echo "Assuming we are NOT in cloud C.I. environment."
fi

flake8 \
  --exclude=mathimg_venv/,venv/,lib/,bin/,dl_third_party/ \
  --max-line-length=100 \
  .

isort --verbose \
  -c \
  --skip .git \
  --skip venv \
  --skip mathimg_venv \
  --skip lib \
  --skip bin \
  --skip dl_third_party \
  .

autopep8_suggestions=$(autopep8 \
  --diff \
  --recursive \
  --exclude mathimg_venv,venv,lib,bin,dl_third_party \
  .
)

if [[ -n "$autopep8_suggestions" ]]; then
  echo "Please fix all autopep8 suggestions. C.I. fails until you do so."
  exit 1
else
  echo "Free from autopep8 suggestions. Congrats :)"
fi

mypy .

#py.test --version # print version (for C.I. logs)
#py.test   # run all py tests

echo 'We assume this was run with '\''set -e'\'' (look at upper lines of this script).'
echo 'Assuming so, then getting here means:'
echo "ci.sh SUCCESS"
