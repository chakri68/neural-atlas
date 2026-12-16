/// <reference lib="webworker" />
import { createHandlers } from "./handlers";
import { serve } from "./rpc";

serve(self, createHandlers());
