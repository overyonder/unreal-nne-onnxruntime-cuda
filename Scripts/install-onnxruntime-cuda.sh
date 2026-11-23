#!/usr/bin/env bash
set -euo pipefail

script_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
plugin_directory="$(cd -- "${script_directory}/.." && pwd)"
download_directory="${plugin_directory}/.third-party-downloads"
header_directory="${plugin_directory}/Source/ThirdParty/OnnxRuntimeCuda/include"
library_directory="${plugin_directory}/Binaries/ThirdParty/OnnxRuntimeCuda/Linux/x86_64"
license_directory="${plugin_directory}/ThirdPartyLicenses"

download_file_and_verify_sha256() {
	local download_url="$1"
	local destination_path="$2"
	local expected_sha256="$3"
	local partial_destination_path="${destination_path}.partial"

	if [[ -f "${destination_path}" ]] && printf '%s  %s\n' "${expected_sha256}" "${destination_path}" | sha256sum --check --status; then
		printf '%s: OK\n' "${destination_path}"
		return
	fi

	rm -f -- "${partial_destination_path}"
	curl --fail --location --output "${partial_destination_path}" "${download_url}"
	printf '%s  %s\n' "${expected_sha256}" "${partial_destination_path}" | sha256sum --check
	mv -- "${partial_destination_path}" "${destination_path}"
}

for required_command in curl sha256sum python3 install find patchelf; do
	command -v "${required_command}" >/dev/null || {
		printf 'Required command is unavailable: %s\n' "${required_command}" >&2
		exit 1
	}
done

# The plugin is built against the engine's own ONNX Runtime headers (ORT_API_VERSION 24), so the C++ API it shares
# with the engine's NNERuntimeORT has one definition. The newer core below still serves API version 24.
engine_directory="${UNREAL_ENGINE_DIRECTORY:?Set UNREAL_ENGINE_DIRECTORY to the Unreal Engine root, the folder holding Engine/}"
engine_header_directory="${engine_directory}/Engine/Plugins/NNE/NNERuntimeORT/Source/ThirdParty/Onnxruntime/Internal"
[[ -f "${engine_header_directory}/onnxruntime_c_api.h" ]] || {
	printf 'No ONNX Runtime headers in %s\n' "${engine_header_directory}" >&2
	exit 1
}

mkdir -p "${download_directory}" "${header_directory}" "${library_directory}" "${license_directory}"

onnxruntime_archive="${download_directory}/microsoft.ml.onnxruntime.gpu.linux.1.26.0.nupkg"
download_file_and_verify_sha256 \
	"https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.26.0/microsoft.ml.onnxruntime.gpu.linux.1.26.0.nupkg" \
	"${onnxruntime_archive}" \
	"cf7943f58b9360fe1448c4baf40ac12ce4175978ecd3fe6f21a4c00976f63a59"

nvidia_cuda_runtime_archive="${download_directory}/nvidia_cuda_runtime_cu12-12.9.79.whl"
nvidia_cuda_nvrtc_archive="${download_directory}/nvidia_cuda_nvrtc_cu12-12.9.86.whl"
nvidia_cublas_archive="${download_directory}/nvidia_cublas_cu12-12.9.1.4.whl"
nvidia_cufft_archive="${download_directory}/nvidia_cufft_cu12-11.4.1.4.whl"
nvidia_curand_archive="${download_directory}/nvidia_curand_cu12-10.3.10.19.whl"
nvidia_nvjitlink_archive="${download_directory}/nvidia_nvjitlink_cu12-12.9.86.whl"
nvidia_cudnn_archive="${download_directory}/nvidia_cudnn_cu12-9.10.2.21.whl"

download_file_and_verify_sha256 \
	"https://files.pythonhosted.org/packages/bc/46/a92db19b8309581092a3add7e6fceb4c301a3fd233969856a8cbf042cd3c/nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl" \
	"${nvidia_cuda_runtime_archive}" \
	"25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3"
download_file_and_verify_sha256 \
	"https://files.pythonhosted.org/packages/b8/85/e4af82cc9202023862090bfca4ea827d533329e925c758f0cde964cb54b7/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl" \
	"${nvidia_cuda_nvrtc_archive}" \
	"210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4"
download_file_and_verify_sha256 \
	"https://files.pythonhosted.org/packages/77/3c/aa88abe01f3be3d1f8f787d1d33dc83e76fec05945f9a28fbb41cfb99cd5/nvidia_cublas_cu12-12.9.1.4-py3-none-manylinux_2_27_x86_64.whl" \
	"${nvidia_cublas_archive}" \
	"453611eb21a7c1f2c2156ed9f3a45b691deda0440ec550860290dc901af5b4c2"
download_file_and_verify_sha256 \
	"https://files.pythonhosted.org/packages/95/f4/61e6996dd20481ee834f57a8e9dca28b1869366a135e0d42e2aa8493bdd4/nvidia_cufft_cu12-11.4.1.4-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl" \
	"${nvidia_cufft_archive}" \
	"c67884f2a7d276b4b80eb56a79322a95df592ae5e765cf1243693365ccab4e28"
download_file_and_verify_sha256 \
	"https://files.pythonhosted.org/packages/31/44/193a0e171750ca9f8320626e8a1f2381e4077a65e69e2fb9708bd479e34a/nvidia_curand_cu12-10.3.10.19-py3-none-manylinux_2_27_x86_64.whl" \
	"${nvidia_curand_archive}" \
	"49b274db4780d421bd2ccd362e1415c13887c53c214f0d4b761752b8f9f6aa1e"
download_file_and_verify_sha256 \
	"https://files.pythonhosted.org/packages/46/0c/c75bbfb967457a0b7670b8ad267bfc4fffdf341c074e0a80db06c24ccfd4/nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl" \
	"${nvidia_nvjitlink_archive}" \
	"e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9"
download_file_and_verify_sha256 \
	"https://files.pythonhosted.org/packages/ba/51/e123d997aa098c61d029f76663dedbfb9bc8dcf8c60cbd6adbe42f76d049/nvidia_cudnn_cu12-9.10.2.21-py3-none-manylinux_2_27_x86_64.whl" \
	"${nvidia_cudnn_archive}" \
	"949452be657fa16687d0930933f032835951ef0892b37d2d53824d1a84dc97a8"

temporary_directory="$(mktemp -d)"
trap 'rm -rf -- "${temporary_directory}"' EXIT

python3 -m zipfile -e "${onnxruntime_archive}" "${temporary_directory}/onnxruntime-package"

for onnxruntime_public_header_path in "${engine_header_directory}"/*.h; do
	install -m 0644 "${onnxruntime_public_header_path}" "${header_directory}/"
done
install -m 0644 "${temporary_directory}/onnxruntime-package/LICENSE" "${license_directory}/ONNXRuntime-LICENSE.txt"
install -m 0644 "${temporary_directory}/onnxruntime-package/ThirdPartyNotices.txt" "${license_directory}/ONNXRuntime-ThirdPartyNotices.txt"

onnxruntime_native_directory="${temporary_directory}/onnxruntime-package/runtimes/linux-x64/native"
install -m 0755 "${onnxruntime_native_directory}/libonnxruntime.so" "${library_directory}/libonnxruntime_cuda_for_unreal.so.1"
install -m 0755 "${onnxruntime_native_directory}/libonnxruntime_providers_shared.so" "${library_directory}/"
install -m 0755 "${onnxruntime_native_directory}/libonnxruntime_providers_cuda.so" "${library_directory}/"

for nvidia_archive in \
	"${nvidia_cuda_runtime_archive}" \
	"${nvidia_cuda_nvrtc_archive}" \
	"${nvidia_cublas_archive}" \
	"${nvidia_cufft_archive}" \
	"${nvidia_curand_archive}" \
	"${nvidia_nvjitlink_archive}" \
	"${nvidia_cudnn_archive}"; do
	archive_name="$(basename -- "${nvidia_archive}" .whl)"
	python3 -m zipfile -e "${nvidia_archive}" "${temporary_directory}/${archive_name}"
	while IFS= read -r -d '' shared_library_path; do
		install -m 0755 "${shared_library_path}" "${library_directory}/$(basename -- "${shared_library_path}")"
	done < <(find "${temporary_directory}/${archive_name}/nvidia" -type f -name '*.so*' -print0)
done

install -m 0644 \
	"${temporary_directory}/nvidia_cuda_runtime_cu12-12.9.79/nvidia_cuda_runtime_cu12-12.9.79.dist-info/licenses/License.txt" \
	"${license_directory}/NVIDIA-CUDA-License.txt"
install -m 0644 \
	"${temporary_directory}/nvidia_cudnn_cu12-9.10.2.21/nvidia_cudnn_cu12-9.10.2.21.dist-info/licenses/License.txt" \
	"${license_directory}/NVIDIA-cuDNN-License.txt"

patchelf --set-soname libonnxruntime_cuda_for_unreal.so.1 "${library_directory}/libonnxruntime_cuda_for_unreal.so.1"
for shared_library_path in "${library_directory}"/*.so*; do
	patchelf --set-rpath '$ORIGIN' "${shared_library_path}"
done

printf 'Installed ONNX Runtime CUDA 1.26.0, CUDA 12.9, and Pascal-compatible cuDNN 9.10 into %s\n' "${library_directory}"
