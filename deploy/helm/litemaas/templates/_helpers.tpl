{{- define "litemaas.fullname" -}}
{{- if contains .Chart.Name .Release.Name -}}
{{- .Release.Name | trunc 54 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 54 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "litemaas.selector" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "litemaas.modelVolume" -}}
- name: model
  hostPath:
    path: {{ required "model.hostPath must name the model directory on each selected node" .Values.model.hostPath | quote }}
    type: Directory
{{- end -}}

{{- define "litemaas.executorProbe" -}}
command:
  - python
  - -c
  - |
    import os

    import grpc

    from litemaas.remote import runtime_pb2 as pb
    from litemaas.remote.runtime_pb2_grpc import ExecutorStub

    with grpc.insecure_channel("127.0.0.1:50051") as channel:
        stub = ExecutorStub(channel)
        info = stub.Describe(pb.DescribeRequest(protocol_version=1), timeout=2)
        if (
            info.role != "hybrid"
            or info.cache_budget_bytes <= 0
            or info.model_revision != os.environ["LITEMAAS_MODEL_REVISION"]
        ):
            raise SystemExit(1)
{{- end -}}
