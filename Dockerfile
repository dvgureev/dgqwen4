FROM vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286

# No weights, credentials, network downloads or live GPUs required for this step.
COPY kernels/*.cu kernels/*.cuh kernels/*.cpp /lab/
COPY engine/*.py /opt/dgqwen4/
COPY engine.lock.json /build/
COPY patches/*.patch /build/patches/
COPY build/compile.sh build/install.py /build/
RUN python3 -B /build/install.py apply \
 && bash /build/compile.sh \
 && python3 -B /build/install.py check

# Keep project and upstream notices together without changing the base image's terms.
COPY LICENSE NOTICE.md engine.lock.json model.lock.json /usr/local/share/doc/dgqwen4/
COPY licenses/Apache-2.0.txt /usr/local/share/doc/dgqwen4/licenses/

ENV PYTHONPATH=/opt/dgqwen4:/model/extras/script_guard
