import io
import json
import math
import os
import tempfile

import boto3
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import altair as alt

from pathlib import Path

from dataclasses import replace

from gpusched.experiments.run_marl import ArgmaxPolicy
from gpusched.learning.checkpoint import load_checkpoint
from gpusched.learning.networks import build_networks
from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.validators import check_workload_jobs
from gpusched.contracts.workload_file import (
    JobRecord,
    compute_content_hash,
    load_workload,
)
from gpusched.workload.synthetic import generate_synthetic
from gpusched.baselines.policies import (
    BestFit,
    FirstFit,
    RandomValid,
    RoundRobinBestFit,
)
from gpusched.contracts.decision import DecisionPoint, Terminal
from gpusched.demo import DemoSession

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("GPU_SCHED_RESULTS_DIR", ROOT / "results"))
def has_r2():
    try:
        return "r2" in st.secrets
    except FileNotFoundError:
        return False


from botocore.config import Config
from botocore.exceptions import ClientError

@st.cache_data(show_spinner="Đang tải trace Philly...")
def get_philly_jobs(relative_path):
    local_path = ROOT / relative_path
    if local_path.is_file():
        _, jobs = load_workload(local_path)
        return jobs

    r2 = st.secrets["r2"]
    client = boto3.client(
        "s3",
        endpoint_url=r2["endpoint_url"],
        aws_access_key_id=r2["access_key_id"],
        aws_secret_access_key=r2["secret_access_key"],
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )
    key = local_path.name  # khớp 3 file ở gốc bucket gpu-scheduling-workloads
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / local_path.name
        try:
            client.download_file(r2["bucket"], key, str(path))
        except ClientError as exc:
            err = exc.response.get("Error", {})
            raise RuntimeError(
                f"R2 download failed: bucket={r2['bucket']!r}, key={key!r}, "
                f"code={err.get('Code')}, message={err.get('Message')}"
            ) from exc
        _, jobs = load_workload(path)
    return jobs


def load_uploaded_jobs(uploaded_file, cfg):
    """Đọc workload JSON của dự án hoặc CSV theo mẫu và kiểm tra dữ liệu."""
    if uploaded_file is None:
        raise ValueError("Hãy chọn file workload trước.")

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(uploaded_file.getvalue().decode("utf-8-sig"))
            raw_jobs = payload["jobs"]
            header = payload["header"]
            if not isinstance(header, dict) or not isinstance(raw_jobs, list):
                raise ValueError("JSON cần có header dạng object và jobs dạng danh sách.")
            hashed_jobs = [JobRecord(**row) for row in raw_jobs]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(
                "JSON không đúng định dạng workload của dự án (cần header và jobs)."
            ) from exc

        expected_hash = header.get("content_hash")
        if not expected_hash or compute_content_hash(hashed_jobs) != expected_hash:
            raise ValueError("Hash workload JSON không khớp; file có thể đã bị sửa hoặc thiếu header.")
        raw_rows = raw_jobs
    elif suffix == ".csv":
        try:
            frame = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            raise ValueError("Không đọc được CSV. Hãy lưu file dưới dạng UTF-8.") from exc
        if frame.columns.duplicated().any():
            raise ValueError("CSV có tên cột bị lặp.")
        required = {
            "job_id", "arrival_time", "gpu_req", "cpu_req", "ram_req", "duration"
        }
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError("CSV thiếu cột bắt buộc: " + ", ".join(missing))
        raw_rows = frame.to_dict(orient="records")
    else:
        raise ValueError("Chỉ hỗ trợ workload .json hoặc .csv.")

    def number(value, field, *, integer=False):
        if isinstance(value, bool):
            raise ValueError(f"Giá trị {field} không được là true/false.")
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Giá trị {field} phải là số.") from exc
        if not math.isfinite(parsed):
            raise ValueError(f"Giá trị {field} phải là số hữu hạn.")
        if integer and not parsed.is_integer():
            raise ValueError(f"Giá trị {field} phải là số nguyên.")
        return int(parsed) if integer else parsed

    jobs = []
    for row_number, row in enumerate(raw_rows, start=1):
        try:
            source_label = row.get("source_label", "custom_upload")
            if not isinstance(source_label, str) or not source_label.strip():
                raise ValueError("source_label phải là chuỗi không rỗng.")
            jobs.append(JobRecord(
                job_id=number(row.get("job_id"), f"job_id ở dòng {row_number}", integer=True),
                arrival_time=number(row.get("arrival_time"), f"arrival_time ở dòng {row_number}"),
                gpu_req=number(row.get("gpu_req"), f"gpu_req ở dòng {row_number}", integer=True),
                cpu_req=number(row.get("cpu_req"), f"cpu_req ở dòng {row_number}", integer=True),
                ram_req=number(row.get("ram_req"), f"ram_req ở dòng {row_number}", integer=True),
                duration=number(row.get("duration"), f"duration ở dòng {row_number}"),
                source_label=source_label,
            ))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Dữ liệu job ở dòng {row_number}: {exc}") from exc

    if not jobs:
        raise ValueError("File workload không có job nào.")
    if any(job.job_id < 0 for job in jobs):
        raise ValueError("job_id phải lớn hơn hoặc bằng 0.")
    if any(job.arrival_time < 0 for job in jobs):
        raise ValueError("arrival_time phải lớn hơn hoặc bằng 0 giây.")

    jobs.sort(key=lambda job: (job.arrival_time, job.job_id))
    errors = check_workload_jobs(jobs, cfg.env, cfg.workload)
    if errors:
        raise ValueError("; ".join(errors))
    return jobs


CONFIG_PATH = ROOT / "configs" / "v1_default.json"
st.set_page_config(
    page_title="GPU Scheduling Demo",
    page_icon="🖥️",
    layout="wide",
)

checkpoint_paths = sorted(RESULTS_DIR.rglob("best.pt")) if RESULTS_DIR.exists() else []
checkpoint_options = {
    f"Policy {index}": path
    for index, path in enumerate(checkpoint_paths, start=1)
}



def load_marl(checkpoint_path):
    checkpoint = load_checkpoint(checkpoint_path)

    config_path = checkpoint_path.parent.parent / "config_snapshot.json"
    cfg = ExperimentConfig.load(config_path)

    seed = checkpoint["metadata"].get("seed")
    if isinstance(seed, int):
        cfg = replace(
            cfg,
            seeds=replace(
                cfg.seeds,
                network_seed=seed,
                policy_seed=seed,
            ),
        )

    expected_hash = checkpoint["metadata"].get("config_hash")
    if expected_hash and cfg.config_hash() != expected_hash:
        raise ValueError("Config snapshot không khớp checkpoint.")

    cfg = replace(
        cfg,
        training=replace(cfg.training, device="cpu"),
    )
    policies = build_networks(
        cfg.env,
        cfg.training,
        cfg.seeds.network_seed,
    )
    saved_policies = checkpoint["training_state"]["policies"]

    for name, state_dict in saved_policies.items():
        if name not in policies:
            raise ValueError(f"Checkpoint có policy không nhận diện được: {name}")
        policies[name].load_state_dict(state_dict)

    return cfg, ArgmaxPolicy(cfg, policies)


def make_baseline(method, cfg):
    baseline_types = {
        "Best Fit": BestFit,
        "First Fit": FirstFit,
        "Round Robin Best Fit": RoundRobinBestFit,
        "Random Valid": RandomValid,
    }
    scheduler_type = baseline_types[method]
    return scheduler_type(
        cfg.env.gpu_per_node,
        cfg.env.cpu_per_node,
        cfg.env.ram_gib_per_node,
    )

def valid_action_labels(decision):
    if decision.decision_type.value == "management":
        return [
            f"Chọn Cluster {index + 1}"
            for index, allowed in enumerate(decision.management_mask or [])
            if allowed
        ]

    actions = [
        f"Allocate vào Node {index + 1}"
        for index, allowed in enumerate(decision.alloc_mask or [])
        if allowed
    ]
    actions.extend(
        f"Forward tới Cluster {index + 1}"
        for index, allowed in enumerate(decision.forward_mask or [])
        if allowed
    )
    return actions


def describe_action(frame):
    action = frame.action
    kind = action.action_type.value

    if kind == "select_cluster":
        if frame.agent_label == "Management agent":
            route = f"Gate → Management agent → Cluster {action.cluster + 1}"
        else:
            route = f"Gate → {frame.agent_label} → Cluster {action.cluster + 1}"
        return f"Job #{frame.decision.job_id}: {route}"
    if kind == "forward":
        return (
            f"Job #{frame.decision.job_id}: Cluster agent "
            f"{frame.decision.current_cluster + 1} → Cluster agent {action.cluster + 1}"
        )

    cluster = frame.decision.current_cluster
    if frame.agent_label.startswith("Hệ thống "):
        return f"Job #{frame.decision.job_id} → Cluster {cluster + 1}, Node {action.node_index + 1}"
    return f"Job #{frame.decision.job_id}: Cluster agent {cluster + 1} → Node {action.node_index + 1}"


def job_block_html(job_id, job, *, active=False, compact=False):
    width = 42 + 10 * job.gpu_req if compact else 52 + 12 * job.gpu_req
    height = 28 if compact else 36
    color = "#dbeafe" if active else "#f1f5f9"
    border = "#2563eb" if active else "#94a3b8"
    detail = f"J{job_id} · {job.gpu_req}G" if compact else f"Job #{job_id} · GPU {job.gpu_req}"
    details_html = "" if compact else f"<small>CPU {job.cpu_req} · RAM {job.ram_req} GiB</small>"
    active_class = "active" if active else ""
    return (
        f'<div class="flow-job-block {active_class}" '
        f'title="Job #{job_id} · GPU {job.gpu_req} · CPU {job.cpu_req} · RAM {job.ram_req} GiB" '
        f'style="display:flex;flex-direction:column;align-items:center;justify-content:center;'
        f'box-sizing:border-box;min-width:{width}px;height:{height}px;margin:3px;'
        f'border-radius:8px;color:#0f172a;font-size:11px;line-height:1.1;text-align:center;'
        f'background:{color};border:2px solid {border};">'
        f'<b>{detail}</b>'
        f'{details_html}'
        f'</div>'
    )


def render_method_chart(rows, methods, x_column, y_column):
    if not rows:
        st.info("Chưa có dữ liệu để vẽ đồ thị.")
        return

    data = pd.DataFrame(rows)
    visible_methods = [
        method for method in methods
        if method in set(data["Phương pháp"])
    ]
    colors = ["#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED"]
    dash_patterns = [[1, 0], [7, 3], [2, 2], [8, 3, 2, 3], [4, 2]]

    chart = (
        alt.Chart(data)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X(f"{x_column}:Q", title=x_column),
            y=alt.Y(f"{y_column}:Q", title=y_column),
            color=alt.Color(
                "Phương pháp:N",
                scale=alt.Scale(
                    domain=visible_methods,
                    range=colors[:len(visible_methods)],
                ),
                legend=alt.Legend(title="Phương pháp"),
            ),
            strokeDash=alt.StrokeDash(
                "Phương pháp:N",
                scale=alt.Scale(
                    domain=visible_methods,
                    range=dash_patterns[:len(visible_methods)],
                ),
                legend=None,
            ),
            detail=alt.Detail("Phương pháp:N"),
            order=alt.Order(f"{x_column}:Q"),
            tooltip=[
                alt.Tooltip("Phương pháp:N", title="Phương pháp"),
                alt.Tooltip(f"{x_column}:Q", title=x_column, format=".2f"),
                alt.Tooltip(f"{y_column}:Q", title=y_column, format=".4f"),
            ],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, use_container_width=True)


def render_flow_diagram(method, session):
    """Sơ đồ trạng thái hàng đợi → Gate → policy → cluster agents/system."""
    simulator = session.simulator
    if simulator is None:
        return

    current = session.current
    is_deciding = not isinstance(current, Terminal)
    current_job_id = current.job_id if is_deciding else None
    is_management = (
        is_deciding and current.decision_type.value == "management"
    )
    active_cluster = (
        current.current_cluster
        if is_deciding and current.decision_type.value == "cluster"
        else None
    )
    pending_placement = getattr(session.scheduler, "_pending", None)

    all_queue_ids = simulator._queue.state.order
    queue_ids = [job_id for job_id in all_queue_ids if job_id != current_job_id]
    queue_blocks = []
    for job_id in queue_ids[:8]:
        job = simulator._jobs[job_id]
        queue_blocks.append(job_block_html(job_id, job))
    if len(queue_ids) > 8:
        queue_blocks.append(
            f'<span style="padding:5px;color:#475569;font-size:12px">+{len(queue_ids) - 8}</span>'
        )
    if not queue_blocks:
        queue_blocks.append('<span style="color:#64748b;font-size:12px">Không còn job chờ</span>')

    if is_deciding:
        gate_detail = (
            f"Job #{current_job_id} ✓ đã qua"
            if is_management
            else f"Job #{current_job_id} ✓ đã chuyển tiếp"
        )
    else:
        gate_detail = "Workload đã xử lý xong"

    if session.uses_agents:
        processor_title = "Management agent"
        processor_icon = "🤖"
        if is_deciding and not is_management:
            processor_detail = "Job đã chuyển tới cluster agent"
            processor_class = "done"
        elif is_management:
            processor_detail = "Management đang chọn cluster"
            processor_class = "active"
        else:
            processor_detail = "Phiên hoàn tất"
            processor_class = "done"
        processor_subtitle = "Actor MARL"
        processor_block = (
            job_block_html(current_job_id, simulator._jobs[current_job_id], active=True)
            if is_management
            else ""
        )
    else:
        system_icons = {
            "Best Fit": "🧮",
            "First Fit": "🚚",
            "Round Robin Best Fit": "🔄",
            "Random Valid": "🎲",
        }
        processor_title = method
        processor_icon = system_icons.get(method, "⚙️")
        processor_subtitle = "Hệ thống chọn vị trí"
        if is_deciding and is_management:
            processor_detail = "Hệ thống đang chọn vị trí"
            processor_class = "active"
        elif is_deciding:
            if pending_placement is not None:
                processor_detail = (
                    f"Đã chọn vị trí: Cluster {pending_placement[0] + 1}, "
                    f"Node {pending_placement[1] + 1}"
                )
            else:
                processor_detail = f"Đang xử lý tại Cluster {active_cluster + 1}"
            processor_class = "active"
        else:
            processor_detail = "Phiên hoàn tất"
            processor_class = "done"
        processor_block = (
            job_block_html(current_job_id, simulator._jobs[current_job_id], active=True)
            if is_deciding
            else ""
        )

    agent_cards = []
    if session.uses_agents:
        for cluster_index in range(session.cfg.env.num_clusters):
            active = cluster_index == active_cluster
            card_class = "active" if active else "idle"
            detail = "Job đang ở đây" if active else "Đang chờ"
            current_block = (
                job_block_html(current_job_id, simulator._jobs[current_job_id], active=True)
                if active and current_job_id is not None
                else ""
            )
            agent_cards.append(
                f'<div class="flow-agent {card_class}">'
                f'<div class="flow-agent-title"><span style="font-size:18px">🤖</span> '
                f'<b>Cluster agent {cluster_index + 1}</b><small>{detail}</small></div>'
                f'{current_block}</div>'
            )
        downstream = (
            "Các cluster agent chuyển job xuống node tương ứng"
        )
    else:
        downstream = "Rule chọn cluster/node trực tiếp; không có cluster agent"

    if not is_deciding:
        movement_note = "Phiên đã kết thúc; job đang chạy sẽ nằm trong node đến khi hoàn tất."
    elif session.uses_agents and is_management:
        movement_note = f"Job #{current_job_id} đang ở Management agent; chọn cluster xong sẽ chuyển xuống agent tương ứng."
    elif session.uses_agents:
        movement_note = f"Job #{current_job_id} đang ở Cluster agent {active_cluster + 1}; action tiếp theo sẽ allocate hoặc forward."
    elif is_management:
        movement_note = f"Job #{current_job_id} đang được {method} xử lý để chọn vị trí."
    elif pending_placement is not None:
        movement_note = (
            f"Job #{current_job_id} đã chọn đích Cluster {pending_placement[0] + 1}, "
            f"Node {pending_placement[1] + 1}; bước kế tiếp đưa block vào node."
        )
    else:
        movement_note = f"Job #{current_job_id} đang được {method} xử lý."

    queue_html = "".join(queue_blocks)
    agents_html = "".join(agent_cards)
    method_class = "marl" if session.uses_agents else "baseline"
    markup = f"""
    <style>
      .flow-wrap {{ font-family: sans-serif; margin: 4px 0 12px; color: #0f172a; }}
      .flow-top {{ display: grid; grid-template-columns: minmax(160px, 1.4fr) 28px minmax(110px, .8fr) 28px minmax(170px, 1.2fr); align-items: center; gap: 5px; }}
      .flow-card {{ min-height: 78px; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 12px; background: #fff; }}
      .flow-card.active {{ border: 2px solid #2563eb; background: #eff6ff; box-shadow: 0 2px 8px #2563eb20; }}
      .flow-card.done {{ border-color: #86efac; background: #f0fdf4; }}
      .flow-head {{ font-size: 13px; font-weight: 750; margin-bottom: 6px; }}
      .flow-detail {{ display: block; margin-top: 5px; color: #475569; font-size: 11px; }}
      .flow-arrow {{ text-align: center; font-size: 22px; color: #64748b; font-weight: 700; }}
      .flow-queue {{ display: flex; flex-wrap: wrap; align-items: center; min-height: 35px; }}
      .flow-job-block {{ display: flex; flex-direction: column; align-items: center; justify-content: center; box-sizing: border-box; margin: 3px; border-radius: 8px; color: #0f172a; font-size: 11px; line-height: 1.1; text-align: center; }}
      .flow-job-block small {{ margin-top: 3px; color: #475569; font-size: 9px; }}
      .flow-job-block.active {{ animation: job-arrive .35s ease-out; box-shadow: 0 2px 8px #2563eb30; }}
      @keyframes job-arrive {{ from {{ opacity: .35; transform: translateX(-16px) scale(.94); }} to {{ opacity: 1; transform: translateX(0) scale(1); }} }}
      .flow-agents {{ display: grid; grid-template-columns: repeat({max(1, session.cfg.env.num_clusters)}, minmax(0, 1fr)); gap: 8px; margin: 8px 0 2px; }}
      .flow-agent {{ border: 1px solid #cbd5e1; border-radius: 9px; padding: 7px 9px; background: #f8fafc; font-size: 12px; }}
      .flow-agent-title {{ display: flex; align-items: center; gap: 6px; min-height: 25px; }}
      .flow-agent-title small {{ margin-left: auto; color: #64748b; font-size: 10px; }}
      .flow-agent.active {{ border: 2px solid #7c3aed; background: #f5f3ff; }}
      .flow-note {{ margin: 6px 0 0; text-align: center; color: #64748b; font-size: 11px; }}
      @media (max-width: 700px) {{ .flow-top {{ grid-template-columns: 1fr; }} .flow-arrow {{ transform: rotate(90deg); }} .flow-agents {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    </style>
    <div class="flow-wrap {method_class}">
      <div class="flow-top">
        <div class="flow-card">
          <div class="flow-head">Hàng đợi · {len(queue_ids)} job chờ</div>
          <div class="flow-queue">{queue_html}</div>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-card {'active' if is_management else ''}">
          <div class="flow-head">🚦 Gate</div>
          <span class="flow-detail">{gate_detail}</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-card {processor_class}">
          <div class="flow-head">{processor_icon} {processor_title}</div>
          <span style="color:#64748b;font-size:10px">{processor_subtitle}</span>
          <span class="flow-detail">{processor_detail}</span>
          {processor_block}
        </div>
      </div>
      {f'<div class="flow-agents">{agents_html}</div>' if session.uses_agents else ''}
      <div class="flow-note">{movement_note} · {downstream}</div>
      <div class="flow-note">Mỗi khối là một job; khối xanh đang di chuyển · khối rộng hơn cần nhiều GPU hơn.</div>
    </div>
    """
    components.html(
        markup,
        height=270 if session.uses_agents else 205,
        scrolling=False,
    )


@st.fragment(run_every="1s")
def render_session_panel(method, session, jobs):
    if "demo_playing" not in st.session_state:
        st.session_state.demo_playing = {}

    playing = st.session_state.demo_playing.setdefault(method, False)

    

    current = session.current

    if isinstance(current, Terminal):
        st.session_state.demo_playing[method] = False
        st.success(f"Hoàn tất tại {current.sim_time:.1f}s.")
    else:
        env = session.cfg.env
        gpu = round(current.job_features[0] * env.gpu_per_node)
        cpu = round(current.job_features[1] * env.cpu_per_node)
        ram = round(current.job_features[2] * env.ram_gib_per_node)

        st.write(f"**Job #{current.job_id}**")
        st.caption(f"GPU {gpu} · CPU {cpu} · RAM {ram} GiB")
        if session.uses_agents:
            current_actor = (
                "Management agent"
                if current.decision_type.value == "management"
                else f"Cluster agent {current.current_cluster + 1}"
            )
            st.write(f"Agent đang quyết định: **{current_actor}**")
        else:
            st.write(f"Hệ thống đang xử lý: **{method}**")
        st.caption(
            "Action hợp lệ: "
            + ", ".join(valid_action_labels(current))
        )

    if session.gate_messages:
        st.caption(f"🚦 {session.gate_messages[-1]}")
        with st.expander(
            f"Lịch sử Gate · {len(session.gate_messages)} thông báo",
            expanded=False,
        ):
            for message in session.gate_messages[-5:]:
                st.caption(message)

    with st.expander("Cluster và node", expanded=True):
        terminal = isinstance(session.current, Terminal)
        controls = st.columns(4)
        step_clicked = controls[0].button("Step", key=f"step_{method}")
        play_clicked = controls[1].button(
            "Pause" if playing else "Play",
            key=f"play_{method}",
        )
        reset_clicked = controls[2].button("Reset", key=f"reset_{method}")
        finish_clicked = controls[3].button(
            "Chạy đến hết",
            key=f"finish_{method}",
            disabled=terminal,
            help="Chạy liên tục đến khi phiên này hoàn tất.",
        )

        if reset_clicked:
            st.session_state.demo_playing[method] = False
            session.start(jobs, seed=session.cfg.seeds.baseline_seed)
        elif finish_clicked and not terminal:
            st.session_state.demo_playing[method] = False
            with st.spinner(f"Đang chạy {method} đến hết..."):
                session.run_to_end()
        elif step_clicked and not terminal:
            st.session_state.demo_playing[method] = False
            session.step()
        elif play_clicked:
            if playing:
                st.session_state.demo_playing[method] = False
            elif not terminal:
                st.session_state.demo_playing[method] = True
                session.step()
        elif playing and not terminal:
            session.step()
        if session.history:
            st.success("📦 Vừa di chuyển: " + describe_action(session.history[-1]))
        render_flow_diagram(method, session)
        clusters = session.resource_snapshot()
        cluster_columns = st.columns(len(clusters))
        for cluster_column, cluster in zip(cluster_columns, clusters):
            with cluster_column:
                with st.container(border=True):
                    st.markdown(f"**Cluster {cluster['cluster_id'] + 1}**")
                    node_columns = st.columns(min(2, len(cluster["nodes"])))
                    for index, node in enumerate(cluster["nodes"]):
                        with node_columns[index % len(node_columns)]:
                            st.caption(f"Node {node['node_id'] + 1}")
                            ratio = node["gpu_used"] / node["gpu_capacity"]
                            st.progress(ratio)
                            st.caption(
                                f"GPU {node['gpu_used']}/{node['gpu_capacity']} · "
                                f"CPU {node['cpu_used']}/{node['cpu_capacity']} · "
                                f"RAM {node['ram_used']}/{node['ram_capacity']} GiB"
                            )
                            if node["running_job_ids"]:
                                job_chips = "".join(
                                    job_block_html(
                                        job_id,
                                        session.simulator._jobs[job_id],
                                        compact=True,
                                    )
                                    for job_id in node["running_job_ids"][:4]
                                )
                                extra_jobs = len(node["running_job_ids"]) - 4
                                if extra_jobs > 0:
                                    job_chips += f'<span style="font-size:10px">+{extra_jobs}</span>'
                                st.markdown(
                                    f'<div style="display:flex;flex-wrap:wrap;align-items:center">{job_chips}</div>',
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.caption("Node trống")

                            recent_frame = session.history[-1] if session.history else None
                            recent_placement = (
                                recent_frame.placement
                                if recent_frame is not None
                                and recent_frame.action.action_type.value == "allocate"
                                else None
                            )
                            recent_job_id = (
                                recent_frame.decision.job_id
                                if recent_placement is not None
                                else None
                            )
                            scheduled_here = (
                                recent_placement is not None
                                and recent_placement.final_cluster == cluster["cluster_id"]
                                and recent_placement.final_node == node["node_id"]
                                and recent_job_id not in node["running_job_ids"]
                            )
                            baseline_target_here = (
                                not session.uses_agents
                                and isinstance(session.current, DecisionPoint)
                                and session.current.decision_type.value == "cluster"
                                and getattr(session.scheduler, "_pending", None)
                                == (cluster["cluster_id"], node["node_id"])
                            )
                            if baseline_target_here:
                                job_id = session.current.job_id
                                st.markdown(
                                    job_block_html(
                                        job_id,
                                        session.simulator._jobs[job_id],
                                        active=True,
                                    ),
                                    unsafe_allow_html=True,
                                )
                                st.caption("Job này sắp được đặt vào node")
                            elif scheduled_here:
                                st.markdown(
                                    job_block_html(
                                        recent_job_id,
                                        session.simulator._jobs[recent_job_id],
                                        active=True,
                                    ),
                                    unsafe_allow_html=True,
                                )
                                status = session.simulator._jobs[recent_job_id].status.value
                                st.caption(
                                    "Job vừa được đặt vào đây"
                                    if status == "running"
                                    else "Job vừa chạy xong tại đây"
                                )


@st.fragment(run_every="1s")
def render_overview(sessions):
    if not sessions:
        st.info("Chọn phương pháp và bấm **Bắt đầu demo** để xem tổng quan.")
        return

    playing_state = st.session_state.demo_playing
    play_col, pause_col, finish_col = st.columns(3)
    if play_col.button("Play All", use_container_width=True):
        for method, session in sessions.items():
            playing_state[method] = not isinstance(session.current, Terminal)
        st.rerun()
    if pause_col.button("Pause All", use_container_width=True):
        for method in sessions:
            playing_state[method] = False
        st.rerun()
    if finish_col.button("Chạy hết tất cả", use_container_width=True):
        for method in sessions:
            playing_state[method] = False
        with st.spinner("Đang chạy các phương pháp đến hết..."):
            for session in sessions.values():
                session.run_to_end()

    use_hours = "Philly" in st.session_state.get("demo_workload_label", "")
    time_unit = "giờ" if use_hours else "giây"
    divisor = 3600 if use_hours else 1

    summaries = []
    progress_rows = []
    for method, session in sessions.items():
        if not session.progress_history:
            continue

        latest = session.progress_history[-1]
        summary = {
            "Phương pháp": method,
            f"Thời gian ({time_unit})": round(latest["sim_time"] / divisor, 2),
            "F_eval tạm tính": round(latest["f_eval_running_avg"], 4),
            "Load imbalance tạm tính": round(
                latest["load_imbalance_running_avg"], 6
            ),
            "Job chờ": latest["jobs_waiting"],
            "Job đang chạy": latest["jobs_running"],
            "Job hoàn tất": latest["jobs_completed"],
        }
        if session.final_metrics is not None:
            summary["F_eval trung bình cuối phiên"] = round(
                session.final_metrics["f_eval"], 4
            )
        summaries.append(summary)

        for point in session.progress_history:
            progress_rows.append({
                "Phương pháp": method,
                f"Thời gian ({time_unit})": point["sim_time"] / divisor,
                **point,
            })

    st.subheader("Trạng thái các phiên")
    st.dataframe(summaries, hide_index=True, use_container_width=True)

    progression_metrics = {
        "f_eval": ("F_eval trung bình lũy kế", "f_eval_running_avg", "F_eval"),
        "feasibility_rate": (
            "Feasibility rate (%)",
            "feasibility_rate",
            "Feasibility rate (%)",
        ),
        "waiting_mean": ("Waiting mean (giây)", "waiting_mean", "Waiting mean (giây)"),
        "waiting_p95": ("Waiting p95 (giây)", "waiting_p95", "Waiting p95 (giây)"),
        "completed_count": ("Số job hoàn tất", "completed_count", "Job hoàn tất"),
        "job_count": ("Tổng số job", "job_count", "Tổng số job"),
        "all_completed": (
            "Đã hoàn tất toàn bộ (0/1)",
            "all_completed",
            "Đã hoàn tất toàn bộ (0/1)",
        ),
        "b4": ("B4 trung bình lũy kế", "b4_running_avg", "B4"),
        "load_imbalance": (
            "Load imbalance trung bình lũy kế",
            "load_imbalance_running_avg",
            "Load imbalance (L)",
        ),
    }
    chosen_metrics = st.multiselect(
        "Đồ thị diễn tiến muốn xem",
        options=list(progression_metrics),
        default=["f_eval", "load_imbalance"],
        format_func=lambda key: progression_metrics[key][0],
        key="overview_progress_metrics",
    )
    metric_explanations = {
        "f_eval": "F_eval trung bình theo thời gian; thấp hơn nghĩa là ít phân mảnh hơn.",
        "feasibility_rate": "Tỷ lệ job đã được allocate trên tổng workload; tăng khi xếp được thêm job.",
        "waiting_mean": "Thời gian chờ trung bình của các job đã được allocate đến thời điểm này.",
        "waiting_p95": "Phân vị 95% thời gian chờ của các job đã được allocate đến thời điểm này.",
        "completed_count": "Số job hoàn tất tích lũy.",
        "job_count": "Tổng job của workload; đường này không đổi theo thời gian.",
        "all_completed": "Giá trị 0 là chưa hoàn tất toàn bộ; 1 là đã hoàn tất toàn bộ workload.",
        "b4": "B4 trung bình theo thời gian, tính bằng cùng công thức với metric cuối phiên.",
        "load_imbalance": "Load imbalance trung bình theo thời gian; thấp hơn nghĩa là cân bằng hơn.",
    }
    for chosen_metric in chosen_metrics:
        _, metric_column, chart_title = progression_metrics[chosen_metric]
        chart_rows = []
        for row in progress_rows:
            value = row.get(metric_column)
            if value is None:
                continue
            if chosen_metric == "feasibility_rate":
                value *= 100
            elif chosen_metric == "all_completed":
                value = int(value)
            chart_rows.append({
                "Phương pháp": row["Phương pháp"],
                f"Thời gian ({time_unit})": row[f"Thời gian ({time_unit})"],
                chart_title: value,
            })
        st.caption(metric_explanations[chosen_metric])
        render_method_chart(
            chart_rows,
            list(sessions),
            f"Thời gian ({time_unit})",
            chart_title,
        )

    final_metric_labels = {
        "f_eval": "F_eval",
        "feasibility_rate": "Feasibility rate",
        "waiting_mean": "Waiting mean (giây)",
        "waiting_p95": "Waiting p95 (giây)",
        "completed_count": "Job hoàn tất",
        "job_count": "Tổng số job",
        "all_completed": "Hoàn tất toàn bộ",
        "b4": "B4",
        "load_imbalance": "Load imbalance (L)",
    }
    st.subheader("Kết quả cuối phiên")
    selected_final_metrics = st.multiselect(
        "Metrics muốn hiện trong bảng",
        options=list(final_metric_labels),
        default=list(final_metric_labels),
        format_func=lambda key: final_metric_labels[key],
        key="overview_final_metrics",
    )
    final_rows = []
    for method, session in sessions.items():
        if session.final_metrics is None:
            continue
        row = {"Phương pháp": method}
        for key in selected_final_metrics:
            value = session.final_metrics.get(key)
            if value is None:
                row[final_metric_labels[key]] = "N/A"
            elif key == "feasibility_rate":
                row[final_metric_labels[key]] = f"{value:.1%}"
            elif key == "all_completed":
                row[final_metric_labels[key]] = "Có" if value else "Không"
            elif key in ("completed_count", "job_count"):
                row[final_metric_labels[key]] = int(value)
            else:
                row[final_metric_labels[key]] = round(value, 4)
        final_rows.append(row)

    if final_rows:
        st.dataframe(final_rows, hide_index=True, use_container_width=True)
    else:
        st.info("Bảng metrics cuối phiên sẽ có dữ liệu khi có phương pháp chạy xong.")

    all_finished = all(
        isinstance(session.current, Terminal)
        for session in sessions.values()
    )
    if all_finished:
        schedule_rows = [
            row
            for session in sessions.values()
            for row in session.schedule_rows()
        ]
        schedule_csv = pd.DataFrame(schedule_rows).to_csv(
            index=False,
            na_rep="",
        ).encode("utf-8-sig")
        st.download_button(
            "Tải lịch xếp job (CSV)",
            data=schedule_csv,
            file_name="gpu_schedule_results.csv",
            mime="text/csv",
            help="Mỗi dòng là kết quả cuối cùng của một job theo một phương pháp.",
            use_container_width=True,
        )
    else:
        st.caption("Chạy xong tất cả phương pháp để tải lịch xếp job.")

st.title("GPU Scheduling — Demo")
st.write("Ứng dụng minh họa cách các phương pháp xếp lịch phân bổ job.")
st.info("Đây là app demo; app không huấn luyện model.")
with st.sidebar:
    st.header("Thiết lập demo")

    philly_files = {
        "Philly mixed · load 0.40": "workloads/philly/t6_2/test_profiles/philly_load_040.json",
        "Philly mixed · load 0.65": "workloads/philly/t6_2/test_profiles/philly_load_065.json",
        "Philly mixed · load 0.85": "workloads/philly/t6_2/test_profiles/philly_load_085.json",
    }
    philly_files = {
        label: relative_path
        for label, relative_path in philly_files.items()
        if (ROOT / relative_path).is_file() or has_r2()
    }
    workload_sources = ["Synthetic"]
    if philly_files:
        workload_sources.append("Philly")
    workload_sources.append("Import file")

    workload_source = st.radio(
        "Nguồn workload",
        workload_sources,
    )

    uploaded_workload = None
    if workload_source == "Synthetic":
        seed = st.number_input("Seed", min_value=0, value=0, step=1)
        job_count = st.number_input(
            "Số lượng job",
            min_value=1,
            max_value=5000,
            value=100,
            step=10,
        )
        offered_load = st.select_slider(
            "Offered load",
            options=[0.40, 0.65, 0.85],
            value=0.65,
        )
    elif workload_source == "Philly":
        philly_workload = st.selectbox(
            "Trace Philly",
            list(philly_files),
        )

        all_jobs = get_philly_jobs(philly_files[philly_workload])
        first_time = min(job.arrival_time for job in all_jobs)
        last_time = max(job.arrival_time for job in all_jobs)

        first_hour = first_time / 3600
        last_hour = last_time / 3600
        default_end_hour = min(last_hour, first_hour + 0.5)

        philly_start_hour = st.number_input(
            "Từ (giờ)",
            min_value=float(first_hour),
            max_value=float(last_hour),
            value=float(first_hour),
            step=0.5,
            key=f"philly_start_hour_{philly_workload}",
        )
        philly_end_hour = st.number_input(
            "Đến (giờ)",
            min_value=float(first_hour),
            max_value=float(last_hour),
            value=float(default_end_hour),
            step=0.5,
            key=f"philly_end_hour_{philly_workload}",
        )

        # Đổi đơn vị để so với arrival_time, vốn được lưu bằng giây.
        philly_start = philly_start_hour * 3600
        philly_end = philly_end_hour * 3600

        if philly_end <= philly_start:
            st.error("Thời điểm kết thúc phải sau thời điểm bắt đầu.")
            philly_selected_jobs = []
        else:
            philly_selected_jobs = [
                job for job in all_jobs
                if philly_start <= job.arrival_time <= philly_end
            ]
            st.caption(f"Tìm thấy {len(philly_selected_jobs)} job trong khoảng này.")
            if len(philly_selected_jobs) < 10:
                st.warning("Khoảng này có ít hơn 10 job. Có thể chọn khoảng dài hơn.")

    else:
        uploaded_workload = st.file_uploader(
            "Chọn workload của bạn",
            type=["json", "csv"],
            help="JSON theo định dạng workload của dự án hoặc CSV theo mẫu bên dưới.",
        )
        st.caption(
            "CSV cần các cột: job_id, arrival_time, gpu_req, cpu_req, ram_req, duration. "
            "Thời gian tính bằng giây."
        )
        sample_csv = pd.DataFrame([
            {"job_id": 0, "arrival_time": 0.0, "gpu_req": 1, "cpu_req": 4, "ram_req": 8, "duration": 3.0},
            {"job_id": 1, "arrival_time": 1.5, "gpu_req": 2, "cpu_req": 8, "ram_req": 16, "duration": 5.0},
            {"job_id": 2, "arrival_time": 3.0, "gpu_req": 4, "cpu_req": 16, "ram_req": 32, "duration": 4.0},
        ]).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Tải CSV mẫu",
            data=sample_csv,
            file_name="workload_template.csv",
            mime="text/csv",
            key="download_workload_template",
        )

    prepare_label = "Nạp workload" if workload_source == "Import file" else "Tạo workload"
    prepare_clicked = st.button(prepare_label, type="primary")

    st.subheader("Phương pháp muốn xem")

    method_rows = [
        ("MARL"),
        ("Best Fit"),
        ("First Fit"),
        ("Round Robin Best Fit"),
        ("Random Valid"),
    ]

    methods = []
    for index, method in enumerate(method_rows):
        check_col, name_col = st.columns([1, 3])
        if check_col.checkbox(
            "",
            value=(method == "Best Fit"),
            key=f"method_{index}",
        ):
            methods.append(method)
        name_col.write(method)

    selected_checkpoint = None

    if "MARL" in methods:
        if checkpoint_options:
            selected_checkpoint = st.selectbox(
                "Mô hình MARL đã huấn luyện",
                list(checkpoint_options),
            )
            st.caption("Mỗi demo dùng một mô hình đã được chọn sau khi đánh giá.")
        else:
            st.error("Không tìm thấy best.pt trong thư mục results/.")



if "demo_jobs" not in st.session_state:
    st.session_state.demo_jobs = None

if prepare_clicked:
    st.session_state.demo_jobs = None
    st.session_state.demo_sessions = {}
    st.session_state.demo_playing = {}
    try:
        cfg = ExperimentConfig.load(CONFIG_PATH)

        if workload_source == "Synthetic":
            _, jobs = generate_synthetic(
                cfg,
                n_jobs=int(job_count),
                offered_load=float(offered_load),
                seed=int(seed),
                workload_id=f"demo_seed{seed}_n{job_count}",
            )
            workload_label = (
                f"Synthetic · seed {seed} · load {offered_load:.2f}"
            )
        elif workload_source == "Philly":
            jobs = philly_selected_jobs
            workload_label = (
                f"{philly_workload} · {philly_start:.0f}–{philly_end:.0f}s"
            )
        else:
            jobs = load_uploaded_jobs(uploaded_workload, cfg)
            workload_label = f"File · {uploaded_workload.name}"

        st.session_state.demo_jobs = jobs
        st.session_state.demo_workload_label = workload_label


    except Exception as exc:
        st.error(f"Không tạo được workload: {exc}")

jobs = st.session_state.demo_jobs

if jobs:
    st.success(
        f"{st.session_state.demo_workload_label} · "
        f"{len(jobs)} job sẵn sàng"
    )
    with st.expander(f"📋 Xem toàn bộ {len(jobs)} jobs", expanded=False):
        st.dataframe(
            [
                {
                    "Job": job.job_id,
                    "Thời gian đến (s)": job.arrival_time,
                    "GPU": job.gpu_req,
                    "CPU": job.cpu_req,
                    "RAM (GiB)": job.ram_req,
                    "Thời lượng (s)": job.duration,
                }
                for job in jobs
            ],
            hide_index=True,
            use_container_width=True,
            height=500,
        )

if "demo_sessions" not in st.session_state:
    st.session_state.demo_sessions = {}

if jobs:
    if st.button("Bắt đầu demo", type="primary"):
        cfg = ExperimentConfig.load(CONFIG_PATH)
        sessions = {}

        marl_scheduler = None

        if "MARL" in methods:
            if selected_checkpoint is None:
                st.error("Chọn checkpoint MARL trước.")
                st.stop()

            checkpoint_path = checkpoint_options[selected_checkpoint]
            cfg, marl_scheduler = load_marl(checkpoint_path)

        for method in methods:
            if method == "MARL":
                scheduler = marl_scheduler
            else:
                scheduler = make_baseline(method, cfg)

            session = DemoSession(cfg, scheduler, method)
            session.start(jobs, seed=cfg.seeds.baseline_seed)
            sessions[method] = session

        st.session_state.demo_sessions = sessions
        st.session_state.demo_playing = {
            method: False for method in sessions
        }

sessions = st.session_state.demo_sessions

if sessions:
    tabs = st.tabs(["Tổng quan", *sessions.keys()])
    with tabs[0]:
        render_overview(sessions)

    for tab, (method, session) in zip(tabs[1:], sessions.items()):
        with tab:
            st.subheader(method)
            render_session_panel(method, session, jobs)
else:
    st.info("Tạo workload, chọn phương pháp rồi bấm **Bắt đầu demo**.")
