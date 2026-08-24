$ErrorActionPreference = 'Stop'

$publicPath = 'D:\RaceNew2026\BridCLEF\birdclef-2026-publicleaderboard-2026-08-23T10_49_41.csv'
$privatePath = 'D:\RaceNew2026\BridCLEF\birdclef-2026-privateleaderboard-2026-08-23T10_49_44.csv'
$outputPath = 'D:\RaceNew2026\BridCLEF\birdclef-leaderboard-rank-comparison.html'

$public = Import-Csv -LiteralPath $publicPath | Where-Object { [int]$_.Rank -gt 0 }
$private = Import-Csv -LiteralPath $privatePath | Where-Object { [int]$_.Rank -gt 0 }
$publicByTeam = @{}
foreach ($row in $public) {
    $publicByTeam[[string]$row.TeamId] = $row
}

$rows = foreach ($row in $private) {
    $publicRow = $publicByTeam[[string]$row.TeamId]
    [pscustomobject]@{
        public = [int]$publicRow.Rank
        private = [int]$row.Rank
        change = ([int]$publicRow.Rank - [int]$row.Rank)
        name = [string]$row.TeamName
        publicScore = [double]$publicRow.Score
        privateScore = [double]$row.Score
    }
}

$data = [ordered]@{
    n = $rows.Count
    points = @($rows)
    topPrivate = @($rows | Sort-Object private | Select-Object -First 15)
    movers = @($rows | Sort-Object @{ Expression = { [math]::Abs([int]$_.change) }; Descending = $true } | Select-Object -First 12)
}
$json = ($data | ConvertTo-Json -Compress -Depth 6).Replace('</script>', '<\/script>')

$fragment = @'
<div id="birdclef-rank-viz">
  <style>
    #birdclef-rank-viz {
      display: grid;
      gap: 1rem;
      color: var(--foreground);
      font-size: var(--font-size-base);
    }
    #birdclef-rank-viz h1 {
      margin: 0;
      font-weight: 500;
    }
    #birdclef-rank-viz p {
      margin: 0;
    }
    #birdclef-rank-viz .rank-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem 1rem;
      align-items: center;
    }
    #birdclef-rank-viz .rank-legend button {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      border: 0;
      padding: 0;
      background: transparent;
      color: var(--foreground);
      font: inherit;
      cursor: pointer;
    }
    #birdclef-rank-viz .rank-legend button[aria-pressed="false"] {
      color: var(--muted-foreground);
      text-decoration: line-through;
    }
    #birdclef-rank-viz .rank-swatch {
      width: 0.65rem;
      height: 0.65rem;
      display: inline-block;
      border-radius: 50%;
      background: var(--viz-series-1);
    }
    #birdclef-rank-viz .rank-swatch.improved { background: var(--viz-series-1); }
    #birdclef-rank-viz .rank-swatch.dropped { background: var(--viz-series-2); }
    #birdclef-rank-viz .rank-swatch.stable { background: var(--viz-series-3); }
    #birdclef-rank-viz .chart-block {
      min-width: 0;
    }
    #birdclef-rank-viz svg {
      display: block;
      width: 100%;
      height: auto;
      overflow: visible;
    }
    #birdclef-rank-viz svg text {
      fill: var(--foreground);
      font-size: 12px;
    }
    #birdclef-rank-viz .axis path,
    #birdclef-rank-viz .axis line {
      stroke: var(--border);
      stroke-width: 1;
    }
    #birdclef-rank-viz .grid line {
      stroke: var(--border);
      stroke-opacity: 0.45;
      stroke-width: 1;
    }
    #birdclef-rank-viz .grid path {
      stroke-width: 0;
    }
    #birdclef-rank-viz .frame {
      fill: transparent;
      stroke: var(--border);
      stroke-width: 1;
    }
    #birdclef-rank-viz .diagonal {
      stroke: var(--muted-foreground);
      stroke-width: 1;
      stroke-dasharray: 4 4;
      opacity: 0.7;
    }
    #birdclef-rank-viz .point,
    #birdclef-rank-viz .rank-dot {
      stroke: var(--background);
      stroke-width: 1;
      cursor: pointer;
    }
    #birdclef-rank-viz .improved { fill: var(--viz-series-1); }
    #birdclef-rank-viz .dropped { fill: var(--viz-series-2); }
    #birdclef-rank-viz .stable { fill: var(--viz-series-3); }
    #birdclef-rank-viz .public-dot { fill: var(--foreground); }
    #birdclef-rank-viz .mover-line.improved { stroke: var(--viz-series-1); }
    #birdclef-rank-viz .mover-line.dropped { stroke: var(--viz-series-2); }
    #birdclef-rank-viz .mover-line.stable { stroke: var(--viz-series-3); }
    #birdclef-rank-viz .mover-line {
      stroke-width: 2;
      opacity: 0.7;
    }
    #birdclef-rank-viz .rank-label {
      fill: var(--foreground);
      font-size: 12px;
    }
    #birdclef-rank-viz .rank-label.muted {
      fill: var(--muted-foreground);
    }
    #birdclef-rank-viz .annotation {
      fill: var(--muted-foreground);
      font-size: 12px;
    }
    #birdclef-rank-viz .tooltip {
      position: absolute;
      pointer-events: none;
      opacity: 0;
      max-width: 18rem;
      padding: 0.45rem 0.6rem;
      background: var(--popover);
      color: var(--popover-foreground);
      border: 1px solid var(--border);
      border-radius: 0.35rem;
      font-size: 12px;
      line-height: 1.35;
      z-index: 2;
    }
  </style>
  <div>
    <h1>BirdCLEF 2026：Public vs Private 排名</h1>
    <p class="text-muted">${DATA_N} 个参赛队伍；排名越小越好。散点图中，点位于对角线上方表示 private 排名提升。</p>
  </div>
  <div class="rank-legend" aria-label="排名变化图例">
    <button type="button" aria-pressed="true" data-series="improved"><span class="rank-swatch improved" aria-hidden="true"></span>private 排名提升</button>
    <button type="button" aria-pressed="true" data-series="dropped"><span class="rank-swatch dropped" aria-hidden="true"></span>private 排名下降</button>
    <button type="button" aria-pressed="true" data-series="stable"><span class="rank-swatch stable" aria-hidden="true"></span>基本稳定</button>
  </div>
  <div class="chart-block">
    <svg id="rank-scatter" role="img" aria-label="Public 与 Private 排名对比散点图"></svg>
  </div>
  <div class="chart-block">
    <svg id="rank-top" role="img" aria-label="Private 前十五名队伍的 Public 与 Private 排名对照图"></svg>
  </div>
  <div id="rank-tooltip" class="tooltip" role="tooltip" aria-hidden="true"></div>
  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <script>
    (() => {
      const root = document.getElementById('birdclef-rank-viz');
      const data = __DATA__;
      const pointClass = d => d.change > 2 ? 'improved' : d.change < -2 ? 'dropped' : 'stable';
      const formatName = (name, max = 24) => name.length > max ? name.slice(0, max - 1) + '…' : name;
      const tooltip = root.querySelector('#rank-tooltip');
      const seriesState = { improved: true, dropped: true, stable: true };

      function showTooltip(event, d) {
        const change = d.change > 0 ? `提升 ${d.change} 位` : d.change < 0 ? `下降 ${Math.abs(d.change)} 位` : '无变化';
        tooltip.innerHTML = `<strong>${d.name}</strong><br>Public #${d.public} · ${d.publicScore.toFixed(5)}<br>Private #${d.private} · ${d.privateScore.toFixed(5)}<br>${change}`;
        const rect = root.getBoundingClientRect();
        tooltip.style.left = `${event.clientX - rect.left + 12}px`;
        tooltip.style.top = `${event.clientY - rect.top + 12}px`;
        tooltip.style.opacity = '1';
        tooltip.setAttribute('aria-hidden', 'false');
      }
      function hideTooltip() {
        tooltip.style.opacity = '0';
        tooltip.setAttribute('aria-hidden', 'true');
      }

      function drawScatter() {
        const svg = d3.select('#rank-scatter');
        const width = Math.max(320, svg.node().parentElement.getBoundingClientRect().width);
        const height = width < 500 ? 430 : 560;
        const margin = { top: 34, right: 18, bottom: 58, left: 70 };
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        svg.attr('viewBox', `0 0 ${width} ${height}`).attr('height', height);
        svg.selectAll('*').remove();
        svg.append('title').text('Public 与 Private 排名对比');
        svg.append('desc').text('每个点代表一支队伍，横轴为 public 排名，纵轴为 private 排名。点越靠左上代表两个榜单都更靠前。');
        const maxRank = data.n;
        const x = d3.scaleLinear().domain([1, maxRank]).range([margin.left, width - margin.right]);
        const y = d3.scaleLinear().domain([1, maxRank]).range([margin.top, height - margin.bottom]);
        const xTicks = width < 500 ? [1, 1000, 2000, 3000, 4094] : [1, 1000, 2000, 3000, 4094];
        const yTicks = xTicks;
        const plot = svg.append('g');
        plot.append('rect').attr('class', 'frame').attr('data-chart-frame', 'true')
          .attr('x', margin.left).attr('y', margin.top).attr('width', plotWidth).attr('height', plotHeight);
        plot.append('g').attr('class', 'grid').attr('transform', `translate(0,${height - margin.bottom})`)
          .call(d3.axisBottom(x).tickValues(xTicks).tickSize(-plotHeight).tickFormat(''));
        plot.append('g').attr('class', 'grid').attr('transform', `translate(${margin.left},0)`)
          .call(d3.axisLeft(y).tickValues(yTicks).tickSize(-plotWidth).tickFormat(''));
        plot.append('line').attr('class', 'diagonal')
          .attr('x1', x(1)).attr('y1', y(1)).attr('x2', x(maxRank)).attr('y2', y(maxRank));
        plot.append('g').attr('class', 'axis').attr('transform', `translate(0,${height - margin.bottom})`)
          .call(d3.axisBottom(x).tickValues(xTicks).tickFormat(d3.format('d')));
        plot.append('g').attr('class', 'axis').attr('transform', `translate(${margin.left},0)`)
          .call(d3.axisLeft(y).tickValues(yTicks).tickFormat(d3.format('d')));
        plot.append('text').attr('class', 'axis-title').attr('data-axis', 'x')
          .attr('x', margin.left + plotWidth / 2).attr('y', height - 14).attr('text-anchor', 'middle').text('Public 排名');
        plot.append('text').attr('class', 'axis-title').attr('data-axis', 'y')
          .attr('transform', `translate(16,${margin.top + plotHeight / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('Private 排名');
        plot.append('text').attr('class', 'annotation').attr('x', margin.left + 5).attr('y', margin.top - 12).text('对角线 = 两榜排名一致');
        const points = plot.append('g').selectAll('circle').data(data.points).join('circle')
          .attr('class', d => `point ${pointClass(d)}`)
          .attr('cx', d => x(d.public)).attr('cy', d => y(d.private))
          .attr('r', d => d.private <= 20 || d.public <= 20 ? 4 : 2.2)
          .attr('fill-opacity', d => d.private <= 20 || d.public <= 20 ? 0.9 : 0.55)
          .attr('data-chart-hit', 'true')
          .attr('data-tooltip', d => `${d.name}: Public #${d.public}, Private #${d.private}`)
          .on('mouseenter', showTooltip).on('mousemove', showTooltip).on('mouseleave', hideTooltip);
        return points;
      }

      function drawTop() {
        const svg = d3.select('#rank-top');
        const width = Math.max(320, svg.node().parentElement.getBoundingClientRect().width);
        const height = data.topPrivate.length * 30 + 90;
        const margin = { top: 30, right: 22, bottom: 52, left: width < 560 ? 150 : 215 };
        const plotWidth = width - margin.left - margin.right;
        const plotHeight = height - margin.top - margin.bottom;
        svg.attr('viewBox', `0 0 ${width} ${height}`).attr('height', height);
        svg.selectAll('*').remove();
        svg.append('title').text('Private 前十五名的榜单迁移');
        svg.append('desc').text('每行显示同一队伍在 public 和 private 榜单中的排名，连线越长表示榜单变化越大。');
        const maxRank = d3.max(data.topPrivate, d => Math.max(d.public, d.private));
        const x = d3.scaleLinear().domain([1, Math.max(50, maxRank)]).range([margin.left, width - margin.right]);
        const y = d3.scaleBand().domain(data.topPrivate.map(d => d.private)).range([margin.top, height - margin.bottom]).padding(0.35);
        const plot = svg.append('g');
        plot.append('rect').attr('class', 'frame').attr('data-chart-frame', 'true')
          .attr('x', margin.left).attr('y', margin.top).attr('width', plotWidth).attr('height', plotHeight);
        plot.append('g').attr('class', 'grid').attr('transform', `translate(0,${height - margin.bottom})`)
          .call(d3.axisBottom(x).ticks(width < 500 ? 4 : 6).tickSize(-plotHeight).tickFormat(''));
        plot.append('g').attr('class', 'axis').attr('transform', `translate(0,${height - margin.bottom})`)
          .call(d3.axisBottom(x).ticks(width < 500 ? 4 : 6).tickFormat(d3.format('d')));
        plot.append('g').attr('class', 'axis').attr('transform', `translate(${margin.left},0)`)
          .call(d3.axisLeft(y).tickFormat(''));
        plot.append('text').attr('class', 'axis-title').attr('data-axis', 'x')
          .attr('x', margin.left + plotWidth / 2).attr('y', height - 12).attr('text-anchor', 'middle').text('排名（越小越好）');
        plot.append('text').attr('class', 'axis-title').attr('data-axis', 'y')
          .attr('transform', `translate(16,${margin.top + plotHeight / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('Private 榜单名次');
        plot.append('text').attr('class', 'annotation').attr('x', margin.left + 5).attr('y', margin.top - 12).text('黑点 = Public · 彩色点 = Private');
        const rows = plot.append('g').selectAll('g').data(data.topPrivate).join('g');
        rows.append('line').attr('class', d => `mover-line ${pointClass(d)}`)
          .attr('x1', d => x(d.public)).attr('x2', d => x(d.private))
          .attr('y1', d => y(d.private) + y.bandwidth() / 2).attr('y2', d => y(d.private) + y.bandwidth() / 2)
          .attr('data-chart-hit', 'true');
        rows.append('circle').attr('class', 'rank-dot public-dot')
          .attr('cx', d => x(d.public)).attr('cy', d => y(d.private) + y.bandwidth() / 2).attr('r', 4)
          .attr('data-tooltip', d => `${d.name}: Public #${d.public}`)
          .on('mouseenter', showTooltip).on('mousemove', showTooltip).on('mouseleave', hideTooltip);
        rows.append('circle').attr('class', d => `rank-dot ${pointClass(d)}`)
          .attr('cx', d => x(d.private)).attr('cy', d => y(d.private) + y.bandwidth() / 2).attr('r', 4)
          .attr('data-tooltip', d => `${d.name}: Private #${d.private}`)
          .on('mouseenter', showTooltip).on('mousemove', showTooltip).on('mouseleave', hideTooltip);
        rows.append('text').attr('class', 'rank-label').attr('x', margin.left - 8)
          .attr('y', d => y(d.private) + y.bandwidth() / 2 + 4).attr('text-anchor', 'end')
          .text(d => `#${d.private} ${formatName(d.name, width < 560 ? 14 : 24)}`);
      }

      function applySeriesVisibility() {
        Object.entries(seriesState).forEach(([series, visible]) => {
          root.querySelectorAll(`.${series}`).forEach(el => { el.style.opacity = visible ? '' : '0.08'; });
        });
      }

      root.querySelectorAll('.rank-legend button').forEach(button => {
        button.addEventListener('click', () => {
          const series = button.dataset.series;
          seriesState[series] = !seriesState[series];
          button.setAttribute('aria-pressed', String(seriesState[series]));
          applySeriesVisibility();
        });
      });

      drawScatter();
      drawTop();
      applySeriesVisibility();
      const observer = new ResizeObserver(() => { drawScatter(); drawTop(); applySeriesVisibility(); });
      observer.observe(root.querySelector('#rank-scatter').parentElement);
      observer.observe(root.querySelector('#rank-top').parentElement);
    })();
  </script>
</div>
'@

$fragment = $fragment.Replace('${DATA_N}', [string]$rows.Count)
$fragment = $fragment.Replace('__DATA__', $json)
$outputDirectory = Split-Path -Parent $outputPath
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
Set-Content -LiteralPath $outputPath -Value $fragment -Encoding utf8
Write-Output $outputPath
