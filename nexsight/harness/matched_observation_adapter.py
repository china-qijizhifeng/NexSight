"""Strict observation/transport adapters using existing NexSight runtime components."""
from __future__ import annotations
import base64
from dataclasses import asdict
import fcntl
import hashlib
import json
import re
from pathlib import Path
import time

from .matched_observation_protocol import ProtocolConfig,SourceFrame,sample_midpoints


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def sanitized_error(value):
    """Retain only error diagnostics, never echoed images or authorization."""
    if isinstance(value,dict):
        value={k:value[k] for k in ('error','message','type','code','param') if k in value}
    text=json.dumps(value,ensure_ascii=False) if not isinstance(value,str) else value
    text=re.sub(r'data:image/[^\s"\\]+','[IMAGE_REDACTED]',text)
    text=re.sub(r'sk-[A-Za-z0-9_-]+','[KEY_REDACTED]',text)
    text=re.sub(r'(?i)Bearer\s+[^\s"\\]+','Bearer [REDACTED]',text)
    return text[:2000]


def media_metadata(video_path: str | Path) -> dict:
    import av
    with av.open(str(video_path)) as container:
        if not container.streams.video: raise ValueError('No source video stream')
        stream=container.streams.video[0]
        rate=stream.average_rate or stream.base_rate or stream.guessed_rate
        duration=float(stream.duration*stream.time_base) if stream.duration is not None else float(container.duration/av.time_base)
        origin=float((stream.start_time or 0)*stream.time_base)
        path=Path(video_path)
        return dict(duration_sec=duration,fps=float(rate),width=stream.width,height=stream.height,
            time_base=str(stream.time_base),origin_sec=origin,codec=stream.codec_context.name,
            source_size=path.stat().st_size,source_mtime_ns=path.stat().st_mtime_ns)


class StrictWindowAdapter:
    def __init__(self,video_path,cache_root,config: ProtocolConfig,metadata=None):
        self.video_path=Path(video_path).resolve()
        self.config=config
        self.metadata=metadata or media_metadata(self.video_path)
        self.video_ref=canonical_hash(dict(path=str(self.video_path),size=self.metadata['source_size'],
            mtime=self.metadata['source_mtime_ns']))
        self.cache=Path(cache_root)/self.video_ref
        self.cache.mkdir(parents=True,exist_ok=True)
    def __call__(self,center,count):
        from fractions import Fraction
        import cv2
        from nexsight.video_tools import _decode_frames_pyav_at_times
        from nexsight.harness.eval_direct_uniform_frames import fit_frame,atomic_write_json
        duration=self.metadata['duration_sec']
        if center is None:
            if count!=self.config.overview_slots: raise ValueError('Overview slot mismatch')
            start,end=0.0,duration
        else:
            if count!=self.config.local_slots: raise ValueError('Local slot mismatch')
            start,end=center-self.config.window_seconds/2,center+self.config.window_seconds/2
            if start<-1e-8 or end>duration+1e-8: raise ValueError('Window outside legal source range')
        requested=sample_midpoints(start,end,count)
        fingerprint=canonical_hash(dict(requested=requested,width=self.config.image_width,
            height=self.config.image_height,jpeg=self.config.jpeg_quality,sampling='midpoints-v1'))
        folder=self.cache/fingerprint;folder.mkdir(exist_ok=True)
        with (folder/'cache.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            manifest_path=folder/'manifest.json'
            if manifest_path.exists():
                stored=json.loads(manifest_path.read_text());items=stored['frames']
                valid_identity=stored.get('source_identity')==self.video_ref and len(items)==count and len({item['source_pts'] for item in items})==count
                valid_identity=valid_identity and all(item['video_ref']==self.video_ref and item['time_base']==self.metadata['time_base']
                    and start-1e-6<=item['timestamp_sec']<=end+1e-6 and Path(item['path']).resolve()==(folder/f'frame_{i:03d}.jpg').resolve()
                    for i,item in enumerate(items))
                if valid_identity and all(Path(item['path']).exists() and hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['image_sha256'] for item in items):
                    return [SourceFrame(**item) for item in items]
            origin=self.metadata['origin_sec'];time_base=Fraction(self.metadata['time_base'])
            frames=[]
            for index,(frame,absolute_time) in enumerate(_decode_frames_pyav_at_times(self.video_path,[t+origin for t in requested])):
                actual=float(absolute_time-origin)
                if not start-1e-6<=actual<=end+1e-6: raise ValueError('Decoded source frame outside requested window')
                pts_value=float(absolute_time/time_base);pts=round(pts_value)
                if abs(pts_value-pts)>1e-3: raise ValueError('Cannot recover exact source PTS identity')
                fitted=fit_frame(frame,self.config.image_width,self.config.image_height)
                ok,encoded=cv2.imencode('.jpg',fitted,[cv2.IMWRITE_JPEG_QUALITY,self.config.jpeg_quality])
                if not ok: raise ValueError('JPEG encoding failed')
                pixels=encoded.tobytes();path=folder/f'frame_{index:03d}.jpg';path.write_bytes(pixels)
                frames.append(SourceFrame(self.video_ref,int(pts),str(time_base),actual,requested[index],str(path),
                    hashlib.sha256(pixels).hexdigest(),self.config.image_width,self.config.image_height))
            if len(frames)!=count or len({frame.identity for frame in frames})!=count:
                raise ValueError('Insufficient distinct decoded frames; no duplicate padding permitted')
            atomic_write_json(manifest_path,dict(frames=[asdict(frame) for frame in frames],source_identity=self.video_ref))
            return frames


def wire_payload(payload):
    """Resolve verified image references only at the transport boundary."""
    result=json.loads(json.dumps(payload))
    for message in result['messages']:
        content=message.get('content')
        if not isinstance(content,list): continue
        for index,item in enumerate(content):
            if item.get('type')!='image_file': continue
            pixels=Path(item['path']).read_bytes()
            if hashlib.sha256(pixels).hexdigest()!=item['sha256']: raise ValueError('Observation artifact changed')
            content[index]={'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(pixels).decode(),'detail':item['detail']}}
    return result


class FixedRetryTransport:
    def __init__(self,base_url,api_key,config,audit):
        self.base_url,self.api_key,self.config,self.audit=base_url,api_key,config,audit
    def __call__(self,payload,logical_call):
        from nexsight.harness.eval_direct_uniform_frames import post_completion
        try: wire=wire_payload(payload)
        except Exception as exc: raise TransportFailure(type(exc).__name__,0) from exc
        fingerprint=canonical_hash(wire)
        self.audit('request',dict(call=logical_call,request=payload,wire_payload_sha256=fingerprint))
        for attempt in range(1,self.config.transport_attempts+1):
            observed=[]
            def capture(value):
                observed.append(dict(value))
                if isinstance(value.get('http_status'),int) and value['http_status']>=400:
                    value=dict(value,error_summary=sanitized_error(value.get('response_body') or value.get('response_text')))
                self.audit('http_attempt',dict(logical_call=logical_call,physical_attempt=attempt,
                    wire_payload_sha256=fingerprint,**value))
            if canonical_hash(wire)!=fingerprint: raise ValueError('Retry payload mutated')
            try:
                response,_=post_completion(self.base_url,self.api_key,wire,self.config.timeout_seconds,0,capture)
                response['_transport_attempts']=attempt
                return response  # Logical invalid output is not a transport retry.
            except Exception as exc:
                last=observed[-1] if observed else {}
                status=last.get('http_status');kind=last.get('exception_type')
                retryable=(status==400 and self.config.retry_http_400 or status in (408,425,429) or isinstance(status,int) and status>=500 or
                    kind in ('Timeout','ReadTimeout','ConnectTimeout','ConnectionError','ChunkedEncodingError'))
                if attempt>=self.config.transport_attempts or not retryable:
                    detail=last.get('response_body') or last.get('response_text') or last.get('exception_type')
                    raise TransportFailure(f'{type(exc).__name__}: HTTP {status}; {sanitized_error(detail)}',attempt) from exc
                time.sleep(min(20,2**attempt))
        raise RuntimeError('Exhausted fixed technical retries')


class TransportFailure(RuntimeError):
    def __init__(self,message,physical_attempts):
        super().__init__(message)
        self.physical_attempts=physical_attempts
