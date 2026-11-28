# Reading the descriptor pipeline dashboard

Open **Dashboards → Artificial Sommelier → Descriptor pipeline**. The same dashboard is available at
`/d/sommelier-pipeline` on Grafana. Leave **Worker instance** set to **All** during a scaling experiment.
Select a replica to inspect its inference time, resident memory and tasks in progress. Throughput includes
a separate line for the entire worker pool.

## Backpressure experiment

Run the batch source long enough to observe steady load with one worker and then with two.
Compare source publications and successful completions on the same interval. A worker handles both API
and source tasks, so avoid a concurrent API load test when comparing rates. Initial queue fill and
the final drain are transient. Short windows can differ even when the full run balances.

| Question | PromQL |
| --- | --- |
| How many tasks did the broker accept per second from the source? | `sum(rate(sommelier_source_published_total[30s]))` |
| How many tasks did workers finish successfully per second? | `sum(rate(sommelier_worker_tasks_total{result="ok"}[30s]))` |
| What did each replica contribute? | `sum by (service_instance_id) (rate(sommelier_worker_tasks_total{result="ok"}[30s]))` |
| What was the combined p95 inference time in seconds? | `histogram_quantile(0.95, sum by (le) (rate(sommelier_inference_duration_seconds_bucket[30s])))` |
| How many tasks are waiting at the broker? | `max by (queue) (rabbitmq_detailed_queue_messages_ready) and on (queue) sommelier_queue_limit` |

The queue panel draws the limit reported by the application. RabbitMQ counts ready messages towards
that limit. Deliveries held by workers have a separate unacknowledged line. When the queue stays
near the limit, the refusal and backoff panels show when the source slowed down. Compare throughput
before and after scaling at similar queue occupancy. A 2× gain requires sufficient demand and spare
CPU and database capacity. Latency percentiles aggregate histogram buckets across replicas before
calculating the percentile. API latency covers `/api/v1/tasks` and measures the response to submission.

Process memory is RSS for each process. The source sends its last sample before exiting, and the
collector can expose that value for up to its metric expiration. Use `docker stats` for the separate
container budget under load.

## Following one task

1. Choose a completed task from the `descriptor_tasks` table and copy its `task_id`. In Grafana Explore,
   select Loki and set the time range to the run. Replace `TASK_UUID` in this query:

   ```logql
   {service_name=~".+"} |= "TASK_UUID" | json | task_id="TASK_UUID"
   ```

2. Expand a matching log line with a `trace_id` and click **Open trace**. Compare the successful publish,
   start of worker processing, inference span and database write. Broker waiting time can be estimated
   from publication and delivery timestamps. A gap also includes transport and scheduling. A source's
   retry delay happens before the accepted publication.
3. Select a span in Tempo and use **Logs for this span**. The configured query finds JSON events with
   that trace ID across services in the selected time window. Select the root span or widen the time
   range to inspect a long-running task.
4. For the last 15 minutes of errors use the dashboard logs panel or query
   `{service_name=~".+"} | json | __error__="" | level=~"ERROR|CRITICAL"`. To inspect worker shutdown,
   query `{service_name="worker"} | json | event=~"worker_stopping|worker_stopped"`.

## Alerts

The **Pipeline** rule group is evaluated every 10 seconds. Queue saturation fires after ready depth
stays strictly above 90% of a positive configured limit for one minute. Brief bursts can fill a queue
without impairing steady operation. For a reproducible demonstration, continue publishing and pause
all consumers after the queue starts filling. Resume the consumers to clear the alert.

A dead letter has already exhausted normal processing. The second rule fires when at least one
message remains in a DLQ for 10 seconds, and resolves when its depth returns to zero. RabbitMQ
reports both ready and unacknowledged messages. During a demonstration leave the failed message
in the DLQ through at least two evaluation cycles. A missing producer or scrape is shown as
**No Data** where the rule has no samples. The source and worker success rates only appear once at
least two samples are available in the rate window.

During the verification run, Grafana first reported the DLQ rule firing at 08:07:30 UTC. The
saturation rule entered Pending at 08:11:26 UTC and Firing at 08:12:26 UTC with the consumers
stopped and the queue filled. The rule API reported evaluation health `ok` for both.
[Observed alert states](../artifacts/observability/alerts.csv)

## Series budget

Each observed combination of label values creates its own time series. For example, assume one API
process, two worker replicas, one source, five active API route templates and four status codes per
route. The API request counter then has at most 5 × 4 = 20 series. Its duration histogram has nine
finite buckets, the overflow bucket, a sum and a count, giving 5 × 12 = 60 series. Two workers each
report ten finite inference buckets plus overflow, sum and count, giving 2 × 13 = 26 series. Their
outcome counters add up to 2 × 3 = 6. These four metric families account for at most 112 series under those assumptions. The remaining
application instruments add three source counters, two worker in-flight gauges, two redelivery
counters, four process memory gauges and one queue limit gauge. The application estimate is
therefore **124 series**. RabbitMQ and backend self-metrics have separate budgets. Starting a new
process with a new instance ID creates a new set over the retention window.

On the running stack use `count({__name__=~"sommelier_.+"})` for the current application total
and `count by (__name__) ({__name__=~"sommelier_.+"})` to identify the largest families.
Adding a distinct task ID to the worker outcome counter would add a series for each observed
task/instance/outcome combination. A file of 6,000 unique tasks that each succeed once would produce
6,000 success series instead of at most two. Retries can add combinations. Look up individual tasks
in log fields and trace attributes.
