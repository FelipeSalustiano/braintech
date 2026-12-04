-- VoltLens: número de série lido pelo modelo na etiqueta do medidor.
--
-- Preenchido por scripts/supabase_carregar.py a partir de data/readings/<lote>/serial.csv
-- (saída de pipelines/read_serial.py). O serial é informação adicional: não muda o status
-- da leitura do display.
--
-- cmp_serial compara o serial lido com o "Numero do medidor" do CSV do leiturista (coluna
-- medidor): 'bate' se os dígitos são iguais, 'diverge' se não, 'na' se falta um dos dois.
-- O recorte do serial fica no bucket "leituras", em <lote>/recortes_serial/.

alter table public.leituras
  add column serial_lido           text,
  add column serial_confianca      real,
  add column serial_score_deteccao real,
  add column serial_recorte_path   text,
  add column cmp_serial            text not null default 'na' check (cmp_serial in ('bate', 'diverge', 'na'));
