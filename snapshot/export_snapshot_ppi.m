function intervals = export_snapshot_ppi(raw,mode)
% Use a systolic-up 30-s waveform acquired at 200 Hz. A rejected segment
% returns an empty table; interval_index preserves gaps between valid runs.
if nargin<2, mode='full'; end
v = quality_window(raw,mode);
intervals = table('Size',[0 3],'VariableTypes',{'double','double','double'}, ...
    'VariableNames',{'interval_index','time_s','ppi_ms'});
if ~v.pass || numel(v.pk) < 2
    return
end
valid = v.cycles(1:end-1,2) == v.cycles(2:end,1);
idx = find(valid);
% Consecutive retained cycles on opposite sides of an invalid cycle have
% a missing interval between them, which must not enter successive differences.
pk = v.pk(:);
intervals = table(idx,(pk(idx+1)-1)/200,(pk(idx+1)-pk(idx))*5, ...
    'VariableNames',intervals.Properties.VariableNames);
end
