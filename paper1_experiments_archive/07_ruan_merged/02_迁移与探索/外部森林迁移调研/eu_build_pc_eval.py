from pathlib import Path
p=Path('eu_expand_four_eval.py')
s=p.read_text().replace('four_season_expansion','four_season_pc')
s=s.replace("new=json.loads((scan/'plan.ready').read_bytes())","""new=json.loads((scan/'plan.ready').read_bytes())
for iteration in range(180):
    standard=home/'four_season_expansion'/'plan.ready'
    if standard.exists():
        same_archive=set(json.loads(standard.read_bytes()))
        new={site:record for site,record in new.items() if site not in same_archive}
        break
    time.sleep(15)
else:
    raise RuntimeError('AWS archive cohort reconciliation pending')""")
s=s.replace('import eu_eval as experiment','''import eu_eval as experiment
offsets={url:shift for row in new.values() for url,shift in row['pc_offsets'].items()}
original_offset=experiment.offset
experiment.offset=lambda url:offsets[url] if url in offsets else original_offset(url)''')
s=s.replace("for name,plan in [('held_out',new),('combined',{**baseline,**new})]:","for name,plan in [('held_out',new)]:")
# Identify the additional imagery archive and retained spectral checks inside the results package.
s=s.replace('    experiment.run()', '''    import eu_summary
    original_finish=eu_summary.finish
    def finish(out, plans, names, put):
        (out/'archive_note.txt').write_text(
            'Additional 2018 all-clear dates from Microsoft Planetary Computer Sentinel-2 L2A. '
            'Original AWS cloudy/clear pairs are retained. The same strict SCL, band, and spatial '
            'criteria apply. Reflectance offsets come from each product XML. Original thirteen '
            'and new same-archive sites are excluded from this cohort.')
        original_finish(out,plans,names,put)
    eu_summary.finish=finish
    experiment.run()''')
compile(s,'eu_expand_pc_eval.py','exec')
Path('eu_expand_pc_eval.py').write_text(s)
