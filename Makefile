.PHONY: test
test:
	cd test; pytest test*.py

.PHONY: reformat
reformat:
	black *.py depanyzed/*.py test/*.py

.PHONY: install_zed_sdk
install_zed_sdk:
	apt-get update
	apt install sudo
	apt install -y zip
	apt install zstd
	ZED_SDK_INSTALLER=ZED_SDK_Tegra_L4T35.3_v4.1.0.zstd.run
	wget --quiet -O ${ZED_SDK_INSTALLER} https://download.stereolabs.com/zedsdk/4.1/l4t35.2/jetsons
	chmod +x ${ZED_SDK_INSTALLER} && ./${ZED_SDK_INSTALLER} -- silent

.PHONY: model
model:
	echo "Be patient!\n This command takes 10 minutes or more.\n And too many ignorable warnings."
	python3 export_all_size.py

.PHONY: whl
whl:
	apt install -y python3.8-venv
	python3 -m venv venv
	. venv/bin/activate
	python3 -m pip install build
	python3 -m build

# ---- x86_64 Linux (Ubuntu 24.04, desktop NVIDIA GPU) ----
# ZED SDK for x86_64. See https://www.stereolabs.com/developers/release for other Ubuntu / CUDA versions.
ZED_SDK_X86_URL ?= https://download.stereolabs.com/zedsdk/5.3/cu13/ubuntu24
VENV ?= .venv

# Run as a normal user (not with sudo): the installer asks for the sudo password itself.
.PHONY: install_zed_sdk_x86
install_zed_sdk_x86:
	wget --quiet -O ZED_SDK_x86.zstd.run $(ZED_SDK_X86_URL)
	chmod +x ZED_SDK_x86.zstd.run
	./ZED_SDK_x86.zstd.run -- silent skip_python
	rm -f ZED_SDK_x86.zstd.run

# Python environment with TensorRT from pip (no CUDA toolkit or pycuda needed).
.PHONY: venv_x86
venv_x86:
	uv venv --seed $(VENV)
	uv pip install -p $(VENV)/bin/python -e ".[dev,x86]"

# pyzed (ZED SDK Python API) into the venv. Needs install_zed_sdk_x86 first.
.PHONY: zed_python_api_x86
zed_python_api_x86:
	cd /usr/local/zed && $(CURDIR)/$(VENV)/bin/python get_python_api.py

.PHONY: model_x86
model_x86:
	$(VENV)/bin/python export_all_size.py

.PHONY: test_x86
test_x86:
	cd test; ../$(VENV)/bin/python -m pytest test*.py
